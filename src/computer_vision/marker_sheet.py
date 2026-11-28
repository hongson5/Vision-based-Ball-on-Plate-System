"""Generate real DICT_4X4_50 fiducials offline; never opens a camera.

Run ``python -m src.computer_vision.marker_sheet --pdf``. Print sheet.svg or
sheet.pdf on A4 at 100% / actual size, with fit-to-page disabled. Measure the
100 mm ruler and each outer black marker edge before using the calibration.
The standalone PNGs contain only the marker (no quiet zone or physical DPI
claim); use the sheet for correctly sized printing.
"""
import argparse
import math
from pathlib import Path
from xml.sax.saxutils import escape

import cv2


MARKER_IDS = (0, 1)
DICTIONARY_NAME = 'DICT_4X4_50'


def _dictionary():
    if not hasattr(cv2, 'aruco'):
        raise RuntimeError('OpenCV ArUco support is required (opencv-contrib-python).')
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def _marker(dictionary, marker_id, pixels):
    if hasattr(cv2.aruco, 'generateImageMarker'):
        return cv2.aruco.generateImageMarker(dictionary, marker_id, pixels, borderBits=1)
    return cv2.aruco.drawMarker(dictionary, marker_id, pixels, borderBits=1)


def _layout(size_mm, quiet_zone_mm):
    """Return mm rectangles and text shared by SVG and PDF renderers."""
    x = (210 - size_mm) / 2
    first_y = 30 + quiet_zone_mm
    second_y = first_y + size_mm + 2 * quiet_zone_mm + 15
    if x - quiet_zone_mm < 10 or second_y + size_mm + quiet_zone_mm + 10 > 255:
        raise ValueError('Marker size and quiet zones do not fit on this A4 sheet.')
    dictionary = _dictionary()
    rectangles = []
    texts = [(15, 14, 5, 'ArUco DICT_4X4_50 - calibration markers'),
             (15, 22, 3.2, 'A4: print at 100% / actual size; disable fit-to-page.')]
    for marker_id, y in zip(MARKER_IDS, (first_y, second_y)):
        cells = _marker(dictionary, marker_id, 6)
        for row in range(6):
            for column in range(6):
                if cells[row, column] == 0:
                    rectangles.append((x + column * size_mm / 6,
                                       y + row * size_mm / 6,
                                       size_mm / 6, size_mm / 6, marker_id))
        texts.append((x, y + size_mm + quiet_zone_mm + 5, 4,
                      f'ID {marker_id} - black edge {size_mm:g} mm'))
    # Ruler is exactly 100 mm between the two endpoint tick centres.
    rectangles.append((25, 269.85, 100, 0.3, None))
    for tick in range(11):
        rectangles.append((25 + tick * 10 - 0.15, 267 if tick % 5 == 0 else 268,
                           0.3, 6 if tick % 5 == 0 else 4, None))
    texts.extend([(25, 280, 3.5, '0                     50                    100 mm'),
                  (25, 287, 3.2, 'Verify ruler = 100 mm and black edges before calibration.')])
    return rectangles, texts


def _svg(rectangles, texts, size_mm, quiet_zone_mm):
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 210 297">',
             f'<metadata>DICT_4X4_50 IDs 0,1; black edge {size_mm:g} mm; quiet zone {quiet_zone_mm:g} mm</metadata>',
             '<rect width="210" height="297" fill="white"/>',
             '<g fill="black" shape-rendering="crispEdges">']
    for x, y, w, h, marker_id in rectangles:
        tag = '' if marker_id is None else f' data-marker-id="{marker_id}"'
        lines.append(f'<rect x="{x:.12g}" y="{y:.12g}" width="{w:.12g}" height="{h:.12g}"{tag}/>')
    lines.append('</g>')
    for x, y, font_size, text in texts:
        lines.append(f'<text x="{x:g}" y="{y:g}" font-family="sans-serif" font-size="{font_size:g}">{escape(text)}</text>')
    lines.append('</svg>')
    return ('\n'.join(lines) + '\n').encode('utf-8')


def _pdf(rectangles, texts):
    """Small vector-only PDF writer, requiring no optional third-party packages."""
    scale = 72 / 25.4
    commands = ['0 g']
    for x, y, w, h, _ in rectangles:
        commands.append(f'{x*scale:.9f} {(297-y-h)*scale:.9f} {w*scale:.9f} {h*scale:.9f} re f')
    for x, y, font_size, text in texts:
        text = text.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')
        commands.append(f'BT /F1 {font_size*scale:.9f} Tf {x*scale:.9f} {(297-y)*scale:.9f} Td ({text}) Tj ET')
    stream = ('\n'.join(commands) + '\n').encode('ascii')
    objects = [b'<< /Type /Catalog /Pages 2 0 R >>',
               b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
               (f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {210*scale:.9f} {297*scale:.9f}] '
                '/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>').encode('ascii'),
               b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
               f'<< /Length {len(stream)} >>\nstream\n'.encode('ascii') + stream + b'endstream']
    result = bytearray(b'%PDF-1.4\n%\xe2\xe3\xcf\xd3\n')
    offsets = [0]
    for index, obj in enumerate(objects, 1):
        offsets.append(len(result))
        result.extend(f'{index} 0 obj\n'.encode('ascii') + obj + b'\nendobj\n')
    xref = len(result)
    result.extend(f'xref\n0 {len(objects)+1}\n0000000000 65535 f \n'.encode('ascii'))
    for offset in offsets[1:]:
        result.extend(f'{offset:010d} 00000 n \n'.encode('ascii'))
    result.extend(f'trailer\n<< /Size {len(objects)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n'.encode('ascii'))
    return bytes(result)


def generate_sheet(output_dir=Path('calibration_assets'), *, size_mm=40,
                   quiet_zone_mm=10, pixels=600, pdf=False, force=False):
    """Write PNGs and an A4 SVG (plus optional PDF), returning their paths.

    Refuse existing targets by default. With force, read every existing target
    before replacing it; never overwrite symlinks or non-regular files.
    """
    if not math.isfinite(size_mm) or size_mm <= 0:
        raise ValueError('size-mm must be finite and positive.')
    if not math.isfinite(quiet_zone_mm) or quiet_zone_mm < 10:
        raise ValueError('quiet-zone-mm must be finite and at least 10 mm.')
    if isinstance(pixels, bool) or not isinstance(pixels, int) or pixels < 6:
        raise ValueError('pixels must be an integer of at least 6.')
    rectangles, texts = _layout(size_mm, quiet_zone_mm)
    dictionary = _dictionary()
    assets = {}
    for marker_id in MARKER_IDS:
        ok, png = cv2.imencode('.png', _marker(dictionary, marker_id, pixels))
        if not ok:
            raise RuntimeError('OpenCV could not encode the marker PNG.')
        assets[f'marker_{marker_id}.png'] = png.tobytes()
    assets['sheet.svg'] = _svg(rectangles, texts, size_mm, quiet_zone_mm)
    if pdf:
        assets['sheet.pdf'] = _pdf(rectangles, texts)
    output_dir = Path(output_dir)
    paths = [output_dir / name for name in assets]
    for path in paths:
        if path.is_symlink():
            raise FileExistsError(f'Refusing symlink target: {path}')
        if path.exists():
            if not path.is_file() or not force:
                raise FileExistsError(f'{path} exists; use --force to replace regular files.')
            path.read_bytes()  # Observe the previous contents before replacing.
    output_dir.mkdir(parents=True, exist_ok=True)
    for path, data in zip(paths, assets.values()):
        with path.open('wb' if force else 'xb') as output:
            output.write(data)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('calibration_assets'))
    parser.add_argument('--size-mm', type=float, default=40, help='Outer black marker edge in mm (default: 40)')
    parser.add_argument('--quiet-zone-mm', type=float, default=10, help='Unmarked white margin, at least 10 mm')
    parser.add_argument('--pixels', type=int, default=600, help='Standalone square PNG width (default: 600)')
    parser.add_argument('--pdf', action='store_true', help='Also write a vector A4 PDF (stdlib, no extra dependency)')
    parser.add_argument('--force', action='store_true', help='Read and replace existing regular output files')
    args = parser.parse_args(argv)
    try:
        paths = generate_sheet(args.output_dir, size_mm=args.size_mm,
                               quiet_zone_mm=args.quiet_zone_mm, pixels=args.pixels,
                               pdf=args.pdf, force=args.force)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    for path in paths:
        print(path.resolve())
    print('Print the A4 sheet at 100% / actual size, not fit-to-page. Measure the 100 mm ruler and black edges.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
