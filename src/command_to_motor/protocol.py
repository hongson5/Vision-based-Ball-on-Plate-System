"""Pure RT1 CRC/sequence packet encoding and degree-to-pulse quantization.

No serial access or side effects. STREAM1 bounds are enforced by transport.
"""
import math


def crc16(data):
    crc=0xffff
    for byte in data:
        crc^=byte<<8
        for _ in range(8):
            crc=((crc<<1)^0x1021)&0xffff if crc&0x8000 else (crc<<1)&0xffff
    return crc


def encode_target(session, sequence, pulses, ttl_ms=150):
    """RT1 session seq ttl p0 p1 p2 CRC\n; ACK must mean accepted, not arrived."""
    for name,value,low,high in (('session',session,1,0xffffffff),
                               ('sequence',sequence,1,0xffffffff),('ttl',ttl_ms,20,250)):
        if type(value) is not int or not low<=value<=high:raise ValueError(name)
    pulses=tuple(pulses)
    if len(pulses)!=3 or any(type(v) is not int or not -1000000<=v<=1000000 for v in pulses):
        raise ValueError('Expected three bounded integer pulse positions.')
    payload=f'RT1 {session} {sequence} {ttl_ms} {pulses[0]} {pulses[1]} {pulses[2]}'.encode('ascii')
    return payload+f' {crc16(payload):04X}\n'.encode('ascii')


def angles_to_pulses(angles, pulses_per_rev=3200):
    angles=tuple(angles)
    if len(angles)!=3 or not all(math.isfinite(a) for a in angles):raise ValueError('Finite three angles required.')
    if not math.isfinite(pulses_per_rev) or pulses_per_rev<=0:raise ValueError('Invalid pulse scale.')
    # Explicit half-away-from-zero quantization, matched by firmware reference convention.
    values=[a*pulses_per_rev/360 for a in angles]
    return tuple(int(math.copysign(math.floor(abs(v)+.5),v)) for v in values)
