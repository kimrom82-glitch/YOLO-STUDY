"""무압축 HEIF('unci') 사진 읽기.

libheif 빌드가 지원하지 않는 한 가지 변형만 다룬다: 타일 없는 8비트 픽셀 단위 배열
(RGB/RGBA/BGRA 등), 압축 없음 또는 deflate/zlib. 그 밖의 구조는 ValueError로 거절한다.
"""
import struct
import zlib

import numpy as np
from PIL import Image

MAX_PIXELS = 100_000_000
CHANNELS = {4: "R", 5: "G", 6: "B", 7: "A"}  # ISO/IEC 23001-17 component_type


def _boxes(data, pos, end):
    while pos + 8 <= end:
        size, kind = struct.unpack_from(">I4s", data, pos)
        head = 8
        if size == 1:
            size, head = struct.unpack_from(">Q", data, pos + 8)[0], 16
        elif size == 0:
            size = end - pos
        if size < head or pos + size > end:
            raise ValueError("손상된 HEIF 구조")
        yield kind, pos + head, pos + size
        pos += size


def _find(data, pos, end, kind):
    found = [(a, b) for k, a, b in _boxes(data, pos, end) if k == kind]
    if len(found) != 1:
        raise ValueError(f"지원하지 않는 HEIF 구조: {kind.decode()} {len(found)}개")
    return found[0]


def _uint(data, pos, size):
    return int.from_bytes(data[pos:pos + size], "big"), pos + size


def _extent(data, pos, item_id):
    """iloc에서 항목의 파일 내 위치(offset, length)를 찾는다."""
    ver = data[pos]
    if ver > 1:
        raise ValueError("지원하지 않는 iloc 버전")
    sizes = data[pos + 4], data[pos + 5]
    off_size, len_size, base_size = sizes[0] >> 4, sizes[0] & 15, sizes[1] >> 4
    index_size = sizes[1] & 15 if ver == 1 else 0
    count, pos = _uint(data, pos + 6, 2)
    for _ in range(count):
        current, pos = _uint(data, pos, 2)
        method = 0
        if ver == 1:
            method, pos = _uint(data, pos, 2)
        pos += 2  # data_reference_index
        base, pos = _uint(data, pos, base_size)
        extents, pos = _uint(data, pos, 2)
        for _ in range(extents):
            pos += index_size
            offset, pos = _uint(data, pos, off_size)
            length, pos = _uint(data, pos, len_size)
            if current == item_id:
                if method & 15 or extents != 1:
                    raise ValueError("지원하지 않는 iloc 구조")
                return base + offset, length
    raise ValueError("이미지 데이터 위치를 찾지 못함")


def decode(data: bytes) -> Image.Image:
    try:
        return _decode(data)
    except (IndexError, struct.error, zlib.error) as exc:
        raise ValueError(f"손상된 HEIF 파일: {exc}") from exc


def _decode(data):
    a, b = _find(data, 0, len(data), b"meta")
    a += 4
    iinf, iinf_end = _find(data, a, b, b"iinf")
    items = [struct.unpack_from(">H", data, p + 4)[0]
             for _, p, _ in _boxes(data, iinf + (6 if data[iinf] == 0 else 8), iinf_end)
             if data[p] == 2 and data[p + 8:p + 12] == b"unci"]
    if len(items) != 1:
        raise ValueError("unci 이미지가 정확히 하나가 아님")

    ipco = _find(data, *_find(data, a, b, b"iprp"), b"ipco")
    kinds = {kind for kind, _, _ in _boxes(data, *ipco)}
    if kinds & {b"irot", b"imir", b"clap"}:
        raise ValueError("회전/자르기가 있는 unci는 지원하지 않음")
    width, height = struct.unpack_from(">II", data, _find(data, *ipco, b"ispe")[0] + 4)
    if not 0 < width * height <= MAX_PIXELS:
        raise ValueError("이미지 크기가 허용 범위를 벗어남")

    p = _find(data, *ipco, b"cmpd")[0]
    n = struct.unpack_from(">I", data, p)[0]
    types = struct.unpack_from(f">{n}H", data, p + 4)

    p = _find(data, *ipco, b"uncC")[0]
    if data[p] != 0:
        raise ValueError("지원하지 않는 uncC 버전")
    n = struct.unpack_from(">I", data, p + 8)[0]
    p += 12
    order = ""
    for i in range(n):
        index, depth, fmt, align = struct.unpack_from(">HBBB", data, p + i * 5)
        if (depth, fmt, align) != (7, 0, 0):
            raise ValueError("8비트가 아닌 unci는 지원하지 않음")
        order += CHANNELS.get(types[index], "?")
    sampling, interleave, block = data[p + n * 5:p + n * 5 + 3]
    layout = struct.unpack_from(">5I", data, p + n * 5 + 4)  # 픽셀·행·타일 정렬, 타일 수-1
    if (sampling, interleave, block) != (0, 1, 0) or any(layout) or sorted(order) not in (list("BGR"), list("ABGR")):
        raise ValueError(f"지원하지 않는 unci 픽셀 배열: {order}")

    offset, length = _extent(data, _find(data, a, b, b"iloc")[0], items[0])
    raw = data[offset:offset + length]
    size = width * height * n
    if b"cmpC" in kinds:
        method = data[_find(data, *ipco, b"cmpC")[0] + 4:][:4]
        if method not in (b"defl", b"zlib"):
            raise ValueError(f"지원하지 않는 압축: {method}")
        raw = zlib.decompressobj(-15 if method == b"defl" else 15).decompress(raw, size)
    if len(raw) < size:
        raise ValueError("픽셀 데이터가 부족함")
    pixels = np.frombuffer(raw, np.uint8, size).reshape(height, width, n)
    image = Image.fromarray(np.ascontiguousarray(pixels[..., [order.index(c) for c in "RGB"]]))
    if "A" in order:  # 투명한 부분은 흰 배경으로 합성
        alpha = Image.fromarray(np.ascontiguousarray(pixels[..., order.index("A")]))
        image = Image.composite(image, Image.new("RGB", image.size, "white"), alpha)
    return image
