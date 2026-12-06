
#!/usr/bin/env python3
import unicodedata

ranges = {
    "Braille": (0x2800, 0x2900),
    "Block Elements": (0x2580, 0x25A0),
    "Geometric Shapes": (0x25A0, 0x2600),
    "Miscellaneous Symbols": (0x2600, 0x2700),
    "Dingbats": (0x2700, 0x27C0),
    "Sextants": (0x1FB00, 0x1FB3C),
    "Legacy Computing": (0x1FB70, 0x1FBA0),
}

for name, (start, end) in ranges.items():
    chars = []
    for cp in range(start, end):
        ch = chr(cp)
        if unicodedata.category(ch)[0] != "C":
            chars.append(ch)

    print(f"\n{name}: {len(chars)}")
    for i in range(0, len(chars), 16):
        print("".join(chars[i:i+16]))
