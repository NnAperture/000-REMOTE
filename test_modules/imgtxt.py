import unicodedata
import regex
from wcwidth import wcwidth
import os
import gc
import struct
import zlib
import warnings
import time
import math
from io import BytesIO
from pathlib import Path

import numpy as np
if not hasattr(np, "row_stack"):
    np.row_stack = np.vstack
from PIL import Image, ImageFont, ImageDraw

from numba import cuda, int32, uint8


# ============================================================
# TCAR FORMAT
# ============================================================

MAGIC = b"TCAR"

VERSION_V1 = 1
VERSION_V2 = 2

HEADER = struct.Struct(">4sBBHH")

CELL_SIZE_V1 = 7
CELL_SIZE_V2 = 10

# Каждый символ описывается сеткой 8x16.
CELL_W = 8
CELL_H = 16
PIXELS_PER_CELL = CELL_W * CELL_H

# Максимальный размер CUDA-блока.
MAX_THREADS = 256

# CUDA-устройство: 0 = первая видеокарта, 1 = вторая.
# Для этой конфигурации целевая карта — RTX 2060.
CUDA_DEVICE = 1

# Unicode-наборы.
UNICODE_RANGES = (
    (0x2800, 0x28FF),  # Braille
    (0x2580, 0x259F),  # Block Elements
    (0x2500, 0x257F),  # Box Drawing
    (0x25A0, 0x25FF),  # Geometric Shapes

    (0x2190, 0x21FF),  # Arrows
    (0x2200, 0x22FF),  # Mathematical Operators
    (0x2300, 0x23FF),  # Miscellaneous Technical
    (0x2900, 0x297F),  # Supplemental Arrows

    (0x2600, 0x26FF),  # Miscellaneous Symbols
    (0x2700, 0x27BF),  # Dingbats
    (0x2B00, 0x2BFF),  # Miscellaneous Symbols and Arrows
)


# ============================================================
# FONT DISCOVERY
# ============================================================

def find_font(font_path=None):

    if font_path:
        path = Path(font_path).expanduser()

        if not path.is_file():
            raise FileNotFoundError(
                f"Шрифт не найден: {path}"
            )

        return str(path)

    candidates = [
        # Windows
        os.path.join(
            os.environ.get("WINDIR", r"C:\Windows"),
            "Fonts",
            "seguisym.ttf"
        ),

        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\seguiemj.ttf",

        # Termux
        str(Path.home() / ".termux" / "font.ttf"),

        # Linux
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]

    for path in candidates:
        if os.path.isfile(path):
            return path

    raise RuntimeError(
        "Не удалось найти системный шрифт."
    )


# ============================================================
# UNICODE CANDIDATES
# ============================================================

def get_unicode_candidates():
    result = []

    emoji_pattern = regex.compile(
        r"\A(?:\p{Emoji}|\p{Extended_Pictographic})\Z"
    )

    for start, end in UNICODE_RANGES:
        for codepoint in range(start, end + 1):
            char = chr(codepoint)

            if not char.isprintable():
                continue

            # Только символы шириной ровно в одну колонку
            if wcwidth(char) != 1:
                continue

            # Исключаем эмодзи и пиктограммы
            if emoji_pattern.fullmatch(char):
                continue

            # Исключаем управляющие и служебные символы
            if unicodedata.category(char).startswith("C"):
                continue

            result.append(codepoint)

    return result


# ============================================================
# FONT COVERAGE
# ============================================================

def get_font_coverage(font_path):

    try:

        from fontTools.ttLib import TTFont

        font = TTFont(font_path)

        coverage = set()

        for table in font["cmap"].tables:
            coverage.update(table.cmap.keys())

        font.close()

        return coverage

    except ImportError:

        warnings.warn(
            "fontTools не установлен. "
            "Проверка наличия символов в шрифте будет приблизительной. "
            "Установи: pip install fonttools"
        )

        return None


# ============================================================
# GLYPH RASTERIZATION
# ============================================================

def build_glyph_database(
    font_path=None,
    font_size=16,
    threshold=128
):

    font_path = find_font(font_path)

    font = ImageFont.truetype(
        font_path,
        font_size
    )

    coverage = get_font_coverage(font_path)

    codepoints = get_unicode_candidates()

    masks = []
    valid_codepoints = []

    for cp in codepoints:

        # U+2800 — пустая Braille-ячейка.
        if cp == 0x2800:

            masks.append(
                np.zeros(
                    PIXELS_PER_CELL,
                    dtype=np.uint8
                )
            )

            valid_codepoints.append(cp)
            continue

        if coverage is not None and cp not in coverage:
            continue

        char = chr(cp)

        try:

            bbox = font.getbbox(char)

            if bbox is None:
                continue

            x0, y0, x1, y1 = bbox

            glyph_w = x1 - x0
            glyph_h = y1 - y0

            if glyph_w <= 0 or glyph_h <= 0:
                continue

            tile = Image.new(
                "L",
                (CELL_W, CELL_H),
                0
            )

            draw = ImageDraw.Draw(tile)

            # Центрируем символ в ячейке.
            x = (CELL_W - glyph_w) // 2 - x0
            y = (CELL_H - glyph_h) // 2 - y0

            draw.text(
                (x, y),
                char,
                font=font,
                fill=255
            )

            pixels = np.asarray(
                tile,
                dtype=np.uint8
            )

            mask = (
                pixels >= threshold
            ).astype(np.uint8)

            # Не добавляем пустые символы,
            # кроме специально добавленного U+2800.
            if not np.any(mask):
                continue

            masks.append(
                mask.reshape(-1)
            )

            valid_codepoints.append(cp)

        except Exception:
            continue

    if not masks:
        raise RuntimeError(
            "В выбранном шрифте не найдено подходящих глифов."
        )

    templates = np.ascontiguousarray(
        np.stack(masks),
        dtype=np.uint8
    )

    codepoints = np.asarray(
        valid_codepoints,
        dtype=np.uint32
    )

    return (
        templates,
        codepoints,
        font_path
    )


# ============================================================
# CUDA: GPU IMAGE PREPARATION (bilinear resize + alpha composite)
# ============================================================

@cuda.jit
def prepare_image_gpu(src, dst, src_w, src_h, dst_w, dst_h, fit_mode, br, bg, bb):
    i = cuda.grid(1)
    total = dst_w * dst_h
    if i >= total:
        return
    x = i % dst_w
    y = i // dst_w
    if fit_mode == 0:  # stretch
        scale_x = src_w / dst_w
        scale_y = src_h / dst_h
        sx = (x + 0.5) * scale_x - 0.5
        sy = (y + 0.5) * scale_y - 0.5
    else:
        if fit_mode == 1:  # contain
            scale = min(dst_w / src_w, dst_h / src_h)
        else:              # cover
            scale = max(dst_w / src_w, dst_h / src_h)
        scaled_w = src_w * scale
        scaled_h = src_h * scale
        ox = (dst_w - scaled_w) * 0.5
        oy = (dst_h - scaled_h) * 0.5
        sx = (x - ox + 0.5) / scale - 0.5
        sy = (y - oy + 0.5) / scale - 0.5
        if fit_mode == 1 and (x < ox or y < oy or x >= ox + scaled_w or y >= oy + scaled_h):
            q = i * 3
            dst[q] = br
            dst[q + 1] = bg
            dst[q + 2] = bb
            return
    x0 = int(math.floor(sx))
    y0 = int(math.floor(sy))
    fx = sx - x0
    fy = sy - y0
    if x0 < 0:
        x0 = 0
        fx = 0.0
    if y0 < 0:
        y0 = 0
        fy = 0.0
    x1 = min(x0 + 1, src_w - 1)
    y1 = min(y0 + 1, src_h - 1)
    if x0 >= src_w:
        x0 = src_w - 1
    if y0 >= src_h:
        y0 = src_h - 1
    x1 = min(x0 + 1, src_w - 1)
    y1 = min(y0 + 1, src_h - 1)
    a = (1.0-fx)*(1.0-fy)
    b = fx*(1.0-fy)
    c = (1.0-fx)*fy
    d = fx*fy
    base00 = (y0*src_w+x0)*4
    base10 = (y0*src_w+x1)*4
    base01 = (y1*src_w+x0)*4
    base11 = (y1*src_w+x1)*4
    q = i*3
    for ch in range(3):
        val = (src[base00+ch]*a + src[base10+ch]*b + src[base01+ch]*c + src[base11+ch]*d)
        alpha = (src[base00+3]*a + src[base10+3]*b + src[base01+3]*c + src[base11+3]*d) / 255.0
        back = br if ch == 0 else (bg if ch == 1 else bb)
        dst[q+ch] = int(max(0.0, min(255.0, val*alpha + back*(1.0-alpha))))


# ============================================================
# CUDA: FIRST PASS
#
# Один CUDA-блок обрабатывает:
#   - одну ячейку изображения;
#   - одну группу кандидатов.
#
# Каждый поток проверяет один глиф.
#
# После проверки кандидатов внутри группы
# выполняется shared-memory reduction.
# ============================================================


@cuda.jit
def optimize_candidates_gpu(
    pixels, templates, codepoints,
    partial_errors, partial_data,
    image_width, total_cells, candidate_count, groups
):
    # 256 threads = 64 candidates x 4 pixel lanes.
    group = cuda.blockIdx.x
    cell = cuda.blockIdx.y
    tid = cuda.threadIdx.x

    candidate_in_group = tid // 4
    lane = tid & 3
    candidate = group * 64 + candidate_in_group

    # Shared memory for candidate statistics.
    fg_r = cuda.shared.array(256, dtype=int32)
    fg_g = cuda.shared.array(256, dtype=int32)
    fg_b = cuda.shared.array(256, dtype=int32)
    fg_n = cuda.shared.array(256, dtype=int32)
    all_r = cuda.shared.array(256, dtype=int32)
    all_g = cuda.shared.array(256, dtype=int32)
    all_b = cuda.shared.array(256, dtype=int32)

    lane_error = cuda.shared.array(256, dtype=int32)
    candidate_error = cuda.shared.array(64, dtype=int32)
    candidate_data = cuda.shared.array((64, 7), dtype=int32)
    reduce_error = cuda.shared.array(64, dtype=int32)
    reduce_data = cuda.shared.array((64, 7), dtype=int32)

    # Cache the 128 RGB pixels of this cell in shared memory.
    pixel_r = cuda.shared.array(128, dtype=uint8)
    pixel_g = cuda.shared.array(128, dtype=uint8)
    pixel_b = cuda.shared.array(128, dtype=uint8)

    cells_per_row = image_width // CELL_W
    cx = cell % cells_per_row
    cy = cell // cells_per_row

    # Load each image pixel only once per CUDA block.
    if tid < 128:
        pix = tid
        x = cx * CELL_W + pix % CELL_W
        y = cy * CELL_H + pix // CELL_W
        pos = (y * image_width + x) * 3

        pixel_r[pix] = pixels[pos]
        pixel_g[pix] = pixels[pos + 1]
        pixel_b[pix] = pixels[pos + 2]

    cuda.syncthreads()

    valid = candidate < candidate_count and cell < total_cells

    sr = 0
    sg = 0
    sb = 0
    sn = 0

    tr = 0
    tg = 0
    tb = 0

    # First pass: calculate foreground and total RGB sums.
    if valid:
        for j in range(32):
            pix = lane * 32 + j

            r = int(pixel_r[pix])
            g = int(pixel_g[pix])
            b = int(pixel_b[pix])

            tr += r
            tg += g
            tb += b

            if templates[candidate, pix] != 0:
                sn += 1
                sr += r
                sg += g
                sb += b

    fg_r[tid] = sr
    fg_g[tid] = sg
    fg_b[tid] = sb
    fg_n[tid] = sn

    all_r[tid] = tr
    all_g[tid] = tg
    all_b[tid] = tb

    cuda.syncthreads()

    # Combine the four pixel lanes belonging to this candidate.
    base = candidate_in_group * 4

    sum_r = 0
    sum_g = 0
    sum_b = 0
    count_fg = 0

    total_r = 0
    total_g = 0
    total_b = 0

    for k in range(4):
        q = base + k

        sum_r += fg_r[q]
        sum_g += fg_g[q]
        sum_b += fg_b[q]
        count_fg += fg_n[q]

        total_r += all_r[q]
        total_g += all_g[q]
        total_b += all_b[q]

    count_bg = 128 - count_fg

    if count_fg > 0:
        fr = (sum_r + count_fg // 2) // count_fg
        f_g = (sum_g + count_fg // 2) // count_fg
        fb = (sum_b + count_fg // 2) // count_fg
    else:
        fr = (total_r + 64) // 128
        f_g = (total_g + 64) // 128
        fb = (total_b + 64) // 128

    if count_bg > 0:
        br = (total_r - sum_r + count_bg // 2) // count_bg
        bg = (total_g - sum_g + count_bg // 2) // count_bg
        bb = (total_b - sum_b + count_bg // 2) // count_bg
    else:
        br = (total_r + 64) // 128
        bg = (total_g + 64) // 128
        bb = (total_b + 64) // 128

    # Second pass: calculate error using cached image pixels.
    err = 0

    if valid:
        for j in range(32):
            pix = lane * 32 + j

            r = int(pixel_r[pix])
            g = int(pixel_g[pix])
            b = int(pixel_b[pix])

            if templates[candidate, pix] != 0:
                dr = r - fr
                dg = g - f_g
                db = b - fb
            else:
                dr = r - br
                dg = g - bg
                db = b - bb

            err += dr * dr + dg * dg + db * db

    lane_error[tid] = err

    cuda.syncthreads()

    # One lane per candidate combines four lane errors.
    if lane == 0:
        e = 0

        for k in range(4):
            e += lane_error[base + k]

        if candidate < candidate_count:
            candidate_error[candidate_in_group] = e

            candidate_data[candidate_in_group, 0] = codepoints[candidate]
            candidate_data[candidate_in_group, 1] = fr
            candidate_data[candidate_in_group, 2] = f_g
            candidate_data[candidate_in_group, 3] = fb
            candidate_data[candidate_in_group, 4] = br
            candidate_data[candidate_in_group, 5] = bg
            candidate_data[candidate_in_group, 6] = bb
        else:
            candidate_error[candidate_in_group] = 1000000000

            for k in range(7):
                candidate_data[candidate_in_group, k] = 0

    cuda.syncthreads()

    # Reduce 64 candidates to one winner.
    if tid < 64:
        reduce_error[tid] = candidate_error[tid]

        for k in range(7):
            reduce_data[tid, k] = candidate_data[tid, k]

    cuda.syncthreads()

    stride = 32

    while stride > 0:
        if tid < stride:
            if reduce_error[tid + stride] < reduce_error[tid]:
                reduce_error[tid] = reduce_error[tid + stride]

                for k in range(7):
                    reduce_data[tid, k] = reduce_data[tid + stride, k]

        cuda.syncthreads()
        stride //= 2

    if tid == 0:
        partial_errors[cell, group] = reduce_error[0]

        for k in range(7):
            partial_data[cell, group, k] = reduce_data[0, k]


# ============================================================
# CUDA: SECOND PASS
#
# Выбираем лучшего кандидата среди победителей групп.
# ============================================================

@cuda.jit
def finalize_candidates_gpu(
    partial_errors,
    partial_data,
    output,
    groups,
    total_cells
):

    cell = cuda.grid(1)

    if cell >= total_cells:
        return

    best_error = 2147483647
    best_group = 0

    # Число групп обычно небольшое.
    for group in range(groups):

        error = partial_errors[cell, group]

        if error < best_error:

            best_error = error
            best_group = group

    codepoint = partial_data[
        cell, best_group, 0
    ]

    fr = partial_data[cell, best_group, 1]
    fg = partial_data[cell, best_group, 2]
    fb = partial_data[cell, best_group, 3]

    br = partial_data[cell, best_group, 4]
    bg = partial_data[cell, best_group, 5]
    bb = partial_data[cell, best_group, 6]

    # 10 байт:
    # 4 байта Unicode codepoint
    # 3 байта foreground RGB
    # 3 байта background RGB

    pos = cell * CELL_SIZE_V2

    output[pos] = (codepoint >> 24) & 255
    output[pos + 1] = (codepoint >> 16) & 255
    output[pos + 2] = (codepoint >> 8) & 255
    output[pos + 3] = codepoint & 255

    output[pos + 4] = fr
    output[pos + 5] = fg
    output[pos + 6] = fb

    output[pos + 7] = br
    output[pos + 8] = bg
    output[pos + 9] = bb


# ============================================================
# IMAGE LOADING
# ============================================================

def load_image(source):

    if isinstance(source, Image.Image):
        return source

    if isinstance(source, bytes):
        return Image.open(BytesIO(source)).copy()

    return Image.open(source).copy()


# ============================================================
# IMAGE PREPARATION
# ============================================================

def prepare_image(
    source,
    width,
    height,
    background=(0, 0, 0),
    fit="contain"
):

    if width <= 0 or height <= 0:
        raise ValueError("Invalid dimensions")

    if len(background) != 3:
        raise ValueError("background must be RGB")

    background = tuple(
        max(0, min(255, int(v)))
        for v in background
    )

    img = load_image(source).convert("RGBA")

    target_w = width * CELL_W
    target_h = height * CELL_H

    canvas = Image.new(
        "RGBA",
        (target_w, target_h),
        (*background, 255)
    )

    if fit == "stretch":

        resized = img.resize(
            (target_w, target_h),
            Image.Resampling.LANCZOS
        )

        canvas.alpha_composite(resized)

    elif fit in ("contain", "cover"):

        if fit == "contain":

            scale = min(
                target_w / img.width,
                target_h / img.height
            )

        else:

            scale = max(
                target_w / img.width,
                target_h / img.height
            )

        new_w = max(
            1,
            round(img.width * scale)
        )

        new_h = max(
            1,
            round(img.height * scale)
        )

        resized = img.resize(
            (new_w, new_h),
            Image.Resampling.LANCZOS
        )

        if fit == "contain":

            x = (target_w - new_w) // 2
            y = (target_h - new_h) // 2

            canvas.alpha_composite(
                resized,
                (x, y)
            )

        else:

            x = (new_w - target_w) // 2
            y = (new_h - target_h) // 2

            resized = resized.crop(
                (
                    x,
                    y,
                    x + target_w,
                    y + target_h
                )
            )

            canvas.alpha_composite(resized)

    else:

        raise ValueError(
            "fit must be contain, cover or stretch"
        )

    return canvas.convert("RGB")


# ============================================================
# GPU ENCODER
# ============================================================

class GPUEncoder:

    def __init__(
        self,
        width,
        height,
        font_path=None,
        font_size=16,
        threads=MAX_THREADS
    ):

        if not cuda.is_available():
            raise RuntimeError(
                "CUDA GPU is not available"
            )

        if width <= 0 or height <= 0:
            raise ValueError("Invalid dimensions")

        if width > 65535 or height > 65535:
            raise ValueError(
                "TCAR dimensions cannot exceed 65535"
            )

        if (
            threads < 1 or
            threads > MAX_THREADS or
            threads & (threads - 1)
        ):

            raise ValueError(
                "threads must be a power of two "
                "between 1 and 256"
            )

        # Важно: выбрать GPU ДО создания любых CUDA-массивов.
        cuda.select_device(CUDA_DEVICE)
        device = cuda.get_current_device()
        device_name = device.name
        if isinstance(device_name, bytes):
            device_name = device_name.decode(errors="replace")

        self.width = width
        self.height = height
        self.threads = threads

        self.total = width * height

        self.closed = False

        # Создаём базу глифов.
        (
            self.host_templates,
            self.host_codepoints,
            self.font_path
        ) = build_glyph_database(
            font_path=font_path,
            font_size=font_size
        )

        self.candidate_count = len(
            self.host_codepoints
        )

        # 64 candidates per block, 4 cooperating pixel lanes each.
        self.candidates_per_block = 64
        self.kernel_threads = 256
        self.groups = (
            self.candidate_count + self.candidates_per_block - 1
        ) // self.candidates_per_block

        # Device memory.
        self.device_source = None
        self.source_capacity = 0
        self.host_source_pinned = None
        self.host_source_capacity = 0
        self.device_pixels = None
        self.device_templates = None
        self.device_codepoints = None

        self.device_partial_errors = None
        self.device_partial_data = None
        self.device_output = None

        # Host memory.
        self.host_output = np.empty(
            self.total * CELL_SIZE_V2,
            dtype=np.uint8
        )

        self._allocate()

    def _allocate(self):

        image_width = self.width * CELL_W
        image_height = self.height * CELL_H

        pixel_count = (
            image_width * image_height * 3
        )

        self.device_pixels = cuda.device_array(
            pixel_count,
            dtype=np.uint8
        )

        self.device_templates = cuda.to_device(
            self.host_templates
        )

        self.device_codepoints = cuda.to_device(
            self.host_codepoints
        )

        self.device_partial_errors = cuda.device_array(
            (self.total, self.groups),
            dtype=np.int32
        )

        self.device_partial_data = cuda.device_array(
            (self.total, self.groups, 7),
            dtype=np.int32
        )

        self.device_output = cuda.device_array(
            self.total * CELL_SIZE_V2,
            dtype=np.uint8
        )

    def encode(
        self,
        source,
        background=(0, 0, 0),
        fit="contain",
        compression=6
    ):
        if self.closed:
            raise RuntimeError("GPUEncoder is unloaded")
        if not 0 <= compression <= 9:
            raise ValueError("Invalid compression level")
        if fit not in ("contain", "cover", "stretch"):
            raise ValueError("fit must be contain, cover or stretch")
        if len(background) != 3:
            raise ValueError("background must be RGB")
        background = tuple(max(0, min(255, int(v))) for v in background)
        t_all = time.perf_counter()

        # Decode image into RGBA.
        t0 = time.perf_counter()

        image = load_image(source).convert("RGBA")
        src_w, src_h = image.size

        src_host = np.asarray(
            image,
            dtype=np.uint8
        ).reshape(-1)

        t_decode = (time.perf_counter() - t0) * 1000.0

        # Copy into reusable pinned host memory and upload to GPU.
        t0 = time.perf_counter()

        if (
            self.host_source_pinned is None
            or self.host_source_capacity < src_host.size
        ):
            self.host_source_pinned = cuda.pinned_array(
                src_host.size,
                dtype=np.uint8
            )
            self.host_source_capacity = src_host.size

        np.copyto(
            self.host_source_pinned[:src_host.size],
            src_host
        )

        if (
            self.device_source is None
            or self.source_capacity < src_host.size
        ):
            self.device_source = cuda.device_array(
                src_host.size,
                dtype=np.uint8
            )
            self.source_capacity = src_host.size

        self.device_source[:src_host.size].copy_to_device(
            self.host_source_pinned[:src_host.size]
        )

        cuda.synchronize()

        t_h2d = (time.perf_counter() - t0) * 1000.0

        # Resize/crop/alpha composite entirely on the selected GPU.
        t0 = time.perf_counter()
        dst_w = self.width * CELL_W
        dst_h = self.height * CELL_H
        mode = 0 if fit == "stretch" else (1 if fit == "contain" else 2)
        prep_blocks = (dst_w * dst_h + 255) // 256
        prepare_image_gpu[prep_blocks, 256](
            self.device_source, self.device_pixels,
            src_w, src_h, dst_w, dst_h, mode,
            background[0], background[1], background[2]
        )
        cuda.synchronize()
        t_prep = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        grid = (self.groups, self.total)
        optimize_candidates_gpu[grid, self.kernel_threads](
            self.device_pixels, self.device_templates, self.device_codepoints,
            self.device_partial_errors, self.device_partial_data,
            dst_w, self.total, self.candidate_count, self.groups
        )
        cuda.synchronize()
        t_pass1 = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        blocks = (self.total + self.threads - 1) // self.threads
        finalize_candidates_gpu[blocks, self.threads](
            self.device_partial_errors, self.device_partial_data,
            self.device_output, self.groups, self.total
        )
        cuda.synchronize()
        t_pass2 = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        self.device_output.copy_to_host(self.host_output)
        t_d2h = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        header = HEADER.pack(MAGIC, VERSION_V2, 0, self.width, self.height)
        raw = header + self.host_output.tobytes()
        result = zlib.compress(raw, level=compression)
        t_zip = (time.perf_counter() - t0) * 1000.0
        total_ms = (time.perf_counter() - t_all) * 1000.0
        return result

    def unload(self):

        if self.closed:
            return

        try:
            cuda.synchronize()

        finally:

            self.device_source = None
            self.source_capacity = 0
            self.device_pixels = None
            self.device_templates = None
            self.device_codepoints = None

            self.device_partial_errors = None
            self.device_partial_data = None
            self.device_output = None

            self.host_templates = None
            self.host_codepoints = None
            self.host_output = None

            gc.collect()

            self.closed = True

    def __enter__(self):

        if self.closed:
            raise RuntimeError(
                "GPUEncoder is unloaded"
            )

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback
    ):

        self.unload()

        return False


# ============================================================
# ONE-SHOT ENCODER
# ============================================================

def encode_image_gpu(
    source,
    width,
    height,
    background=(0, 0, 0),
    fit="contain",
    compression=6,
    threads=MAX_THREADS,
    font_path=None,
    font_size=16
):

    with GPUEncoder(
        width,
        height,
        font_path=font_path,
        font_size=font_size,
        threads=threads
    ) as encoder:

        return encoder.encode(
            source,
            background=background,
            fit=fit,
            compression=compression
        )


# ============================================================
# DECODER
# Supports TCAR v1 and v2
# ============================================================

def decode_image(data):

    raw = zlib.decompress(data)

    if len(raw) < HEADER.size:
        raise ValueError("Invalid TCAR file")

    magic, version, flags, width, height = (
        HEADER.unpack_from(raw)
    )

    if magic != MAGIC:
        raise ValueError("Invalid TCAR magic")

    if width == 0 or height == 0:
        raise ValueError("Invalid dimensions")

    if version == VERSION_V1:
        cell_size = CELL_SIZE_V1

    elif version == VERSION_V2:
        cell_size = CELL_SIZE_V2

    else:
        raise ValueError(
            f"Unsupported TCAR version: {version}"
        )

    expected = (
        HEADER.size +
        width * height * cell_size
    )

    if len(raw) != expected:
        raise ValueError(
            "Invalid TCAR data size"
        )

    pos = HEADER.size

    output = []

    for y in range(height):

        line = []

        for x in range(width):

            if version == VERSION_V1:

                mask = raw[pos]
                pos += 1

                fr, fg, fb = raw[pos:pos + 3]
                pos += 3

                br, bg, bb = raw[pos:pos + 3]
                pos += 3

                codepoint = 0x2800 + mask

            else:

                codepoint = int.from_bytes(
                    raw[pos:pos + 4],
                    "big"
                )

                pos += 4

                if codepoint > 0x10FFFF:
                    raise ValueError(
                        "Invalid Unicode codepoint"
                    )

                fr, fg, fb = raw[pos:pos + 3]
                pos += 3

                br, bg, bb = raw[pos:pos + 3]
                pos += 3

            char = chr(codepoint)

            line.append(
                f"\033[38;2;{fr};{fg};{fb}m"
                f"\033[48;2;{br};{bg};{bb}m"
                f"{char}"
            )

        line.append("\033[0m")

        output.append(
            "".join(line)
        )

    return "\n".join(output)


# ============================================================
# PRINT / SAVE / LOAD
# ============================================================

def print_encoded(data):

    print(
        decode_image(data),
        end="\033[0m\n"
    )


def save_encoded(data, filename):

    with open(filename, "wb") as f:
        f.write(data)


def load_encoded(filename):

    with open(filename, "rb") as f:
        return f.read()

# ============================================================
# TWO-SLOT ASYNC GPU PIPELINE
# ============================================================

class GPUEncoderPipeline:
    """Multiple independent frame slots scheduled on one CUDA device.

    Each slot owns its image/intermediate/output buffers and CUDA stream.
    H2D, PREP, PASS1, PASS2 and D2H are enqueued asynchronously. Different
    slots may overlap where the GPU and driver support concurrent work.
    All CUDA API calls are made by the caller thread.
    """

    def __init__(
        self,
        width,
        height,
        font_path=None,
        font_size=16,
        threads=MAX_THREADS,
        slots=2,
        compression=6,
    ):
        if not cuda.is_available():
            raise RuntimeError("CUDA GPU is not available")
        if width <= 0 or height <= 0 or width > 65535 or height > 65535:
            raise ValueError("Invalid dimensions")
        if threads < 1 or threads > MAX_THREADS or threads & (threads - 1):
            raise ValueError("threads must be a power of two between 1 and 256")
        if slots < 1 or slots > 4:
            raise ValueError("slots must be between 1 and 4")
        if not 0 <= compression <= 9:
            raise ValueError("Invalid compression level")

        cuda.select_device(CUDA_DEVICE)
        dev = cuda.get_current_device()
        name = dev.name.decode(errors="replace") if isinstance(dev.name, bytes) else dev.name

        self.width = width
        self.height = height
        self.total = width * height
        self.threads = threads
        self.compression = compression
        self.closed = False
        self.dst_w = width * CELL_W
        self.dst_h = height * CELL_H

        (self.host_templates, self.host_codepoints, self.font_path) = build_glyph_database(
            font_path=font_path,
            font_size=font_size,
        )
        self.candidate_count = len(self.host_codepoints)
        self.candidates_per_block = 64
        self.kernel_threads = 256
        self.groups = (self.candidate_count + 63) // 64

        # Immutable lookup data is shared safely by both streams.
        self.device_templates = cuda.to_device(self.host_templates)
        self.device_codepoints = cuda.to_device(self.host_codepoints)
        self.slots = []

        pixel_count = self.dst_w * self.dst_h * 3
        for _ in range(slots):
            stream = cuda.stream()
            # Numba Stream has no is_done(); use a CUDA event as a completion fence.
            completion_event = cuda.event(timing=False)
            slot = {
                "stream": stream,
                "completion_event": completion_event,
                "busy": False,
                "seq": None,
                "started": 0.0,
                "source_capacity": 0,
                "device_source": None,
                "host_source": None,
                "host_source_capacity": 0,
                "device_pixels": cuda.device_array(pixel_count, dtype=np.uint8),
                "partial_errors": cuda.device_array((self.total, self.groups), dtype=np.int32),
                "partial_data": cuda.device_array((self.total, self.groups, 7), dtype=np.int32),
                "device_output": cuda.device_array(self.total * CELL_SIZE_V2, dtype=np.uint8),
                "host_output": cuda.pinned_array(self.total * CELL_SIZE_V2, dtype=np.uint8),
                "src_w": 0,
                "src_h": 0,
                "background": (0, 0, 0),
                "fit": "contain",
            }
            self.slots.append(slot)

    def has_free_slot(self):
        return any(not slot["busy"] for slot in self.slots)

    def submit(self, source, seq, background=(0, 0, 0), fit="contain"):
        """Decode and enqueue one frame. Returns False if all slots are busy."""
        if self.closed:
            raise RuntimeError("GPUEncoderPipeline is closed")
        if fit not in ("contain", "cover", "stretch"):
            raise ValueError("fit must be contain, cover or stretch")
        if len(background) != 3:
            raise ValueError("background must be RGB")
        background = tuple(max(0, min(255, int(v))) for v in background)

        slot = next((s for s in self.slots if not s["busy"]), None)
        if slot is None:
            return False

        t0 = time.perf_counter()
        image = load_image(source).convert("RGBA")
        src_w, src_h = image.size
        src_host = np.ascontiguousarray(np.asarray(image, dtype=np.uint8)).reshape(-1)
        decode_ms = (time.perf_counter() - t0) * 1000.0

        # Pinned host input is retained by the slot until its stream completes.
        if slot["host_source"] is None or slot["host_source_capacity"] < src_host.size:
            slot["host_source"] = cuda.pinned_array(src_host.size, dtype=np.uint8)
            slot["host_source_capacity"] = src_host.size
        np.copyto(slot["host_source"][:src_host.size], src_host)

        if slot["device_source"] is None or slot["source_capacity"] < src_host.size:
            slot["device_source"] = cuda.device_array(src_host.size, dtype=np.uint8)
            slot["source_capacity"] = src_host.size

        stream = slot["stream"]
        slot["device_source"][:src_host.size].copy_to_device(
            slot["host_source"][:src_host.size], stream=stream
        )

        mode = 0 if fit == "stretch" else (1 if fit == "contain" else 2)
        prep_blocks = (self.dst_w * self.dst_h + 255) // 256
        prepare_image_gpu[prep_blocks, 256, stream](
            slot["device_source"], slot["device_pixels"],
            src_w, src_h, self.dst_w, self.dst_h, mode,
            background[0], background[1], background[2],
        )

        optimize_candidates_gpu[(self.groups, self.total), self.kernel_threads, stream](
            slot["device_pixels"], self.device_templates, self.device_codepoints,
            slot["partial_errors"], slot["partial_data"],
            self.dst_w, self.total, self.candidate_count, self.groups,
        )

        blocks = (self.total + self.threads - 1) // self.threads
        finalize_candidates_gpu[blocks, self.threads, stream](
            slot["partial_errors"], slot["partial_data"],
            slot["device_output"], self.groups, self.total,
        )

        slot["device_output"].copy_to_host(slot["host_output"], stream=stream)
        # Event is queued after D2H, so query() means every operation for this
        # frame (including the host output transfer) has completed.
        slot["completion_event"].record(stream)
        slot["seq"] = seq
        slot["started"] = time.perf_counter()
        slot["busy"] = True
        slot["src_w"] = src_w
        slot["src_h"] = src_h
        slot["background"] = background
        slot["fit"] = fit
        return True

    def collect(self):
        """Return all completed (sequence, TCAR bytes) pairs without blocking."""
        if self.closed:
            return []
        completed = []
        for slot in self.slots:
            if not slot["busy"] or not slot["completion_event"].query():
                continue

            t0 = time.perf_counter()
            header = HEADER.pack(MAGIC, VERSION_V2, 0, self.width, self.height)
            raw = header + slot["host_output"].tobytes()
            result = zlib.compress(raw, level=self.compression)
            zip_ms = (time.perf_counter() - t0) * 1000.0
            elapsed_ms = (time.perf_counter() - slot["started"]) * 1000.0
            seq = slot["seq"]
            completed.append((seq, result))
            slot["busy"] = False
            slot["seq"] = None
        return completed

    def close(self):
        if self.closed:
            return
        for slot in self.slots:
            try:
                slot["stream"].synchronize()
            except Exception:
                pass
            slot["device_source"] = None
            slot["device_pixels"] = None
            slot["partial_errors"] = None
            slot["partial_data"] = None
            slot["device_output"] = None
            slot["host_source"] = None
            slot["host_output"] = None
        self.device_templates = None
        self.device_codepoints = None
        self.host_templates = None
        self.host_codepoints = None
        self.slots.clear()
        gc.collect()
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False
