import imgtxt
import pyautogui
import shutil
import time
from collections import deque
import sys

SLOTS = 4
QUEUE_SIZE = 4
CAPTURE_INTERVAL = 0.03

pipeline = None
current_size = None
pending = deque(maxlen=QUEUE_SIZE)
next_sequence = 0
last_displayed_sequence = 0
latest_result = None

try:
    while True:
        columns, lines = shutil.get_terminal_size()
        width = columns
        height = max(1, lines - 2)
        new_size = (width, height)

        if new_size != current_size:
            if pipeline is not None:
                pipeline.close()
            pending.clear()
            pipeline = imgtxt.GPUEncoderPipeline(
                width,
                height,
                slots=SLOTS,
                compression=6,
            )
            current_size = new_size
            print(f"[use] Активных CUDA-слотов: {SLOTS}")

        # Захват следующего кадра идёт, пока предыдущие кадры обрабатываются GPU.
        screenshot = pyautogui.screenshot()
        next_sequence += 1
        if len(pending) == QUEUE_SIZE:
            pending.popleft()
        pending.append((next_sequence, screenshot))

        # Заполняем все свободные слоты; у каждого собственные буферы и stream.
        while pending and pipeline.has_free_slot():
            seq, frame = pending[0]
            if pipeline.submit(frame, seq):
                pending.popleft()
            else:
                break

        # Забираем завершившиеся кадры, не ожидая остальные слоты.
        for seq, data in pipeline.collect():
            if seq > last_displayed_sequence and (
                latest_result is None or seq > latest_result[0]
            ):
                latest_result = (seq, data)

        if latest_result is not None:
            last_displayed_sequence = latest_result[0]

            image = imgtxt.decode_image(latest_result[1])
            sys.stdout.write("\033[H" + image + "\033[J")
            sys.stdout.flush()

            latest_result = None

        time.sleep(CAPTURE_INTERVAL)

except KeyboardInterrupt:
    pass
finally:
    if pipeline is not None:
        pipeline.close()
