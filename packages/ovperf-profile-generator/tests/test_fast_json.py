# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional decoding preserves standard JSON values and failure behavior."""
import json,math,random,struct
import pytest
from ovperf import profile_common


@pytest.fixture
def enabled(monkeypatch):
    pytest.importorskip('msgspec')
    monkeypatch.setenv('OVPERF_PROFILE_FAST_JSON','1')


@pytest.mark.parametrize('raw',[
    '18446744073709551616','-9223372036854775809','1'+'0'*100,
    'NaN','Infinity','-Infinity','1e400','-0.0','[null,true,false]',
    '{"a":1,"a":2}','"\\ud800"','"<script>λ\\u2028"',
])
def test_fast_json_matches_standard_values_and_types(enabled,raw):
    expected=json.loads(raw);actual=profile_common._json_loads(raw)
    assert type(actual) is type(expected)
    if isinstance(expected,float):
        assert struct.pack('d',actual)==struct.pack('d',expected)
    else: assert actual==expected


def test_fast_json_preserves_float_bits(enabled):
    rng=random.Random(91)
    for _ in range(3000):
        value=struct.unpack('d',rng.randbytes(8))[0]
        if math.isfinite(value):
            assert struct.pack('d',profile_common._json_loads(json.dumps(value)))==struct.pack('d',value)


@pytest.mark.parametrize('raw',[b'\xff',b'[1,]',b'{"a":',b'\xef\xbb\xbf{"a":1}', '{"a":1}'.encode('utf-16')])
@pytest.mark.parametrize('strict',[False,True])
def test_fast_json_matches_encoding_and_failure_behavior(enabled,raw,strict):
    try:expected=json.loads(raw.decode('utf-8') if strict else raw)
    except (ValueError,UnicodeError,TypeError):
        with pytest.raises((ValueError,UnicodeError,TypeError)):
            profile_common._json_loads(raw,utf8_only=strict)
    else: assert profile_common._json_loads(raw,utf8_only=strict)==expected


def test_default_decoder_does_not_require_optional_dependency(monkeypatch):
    monkeypatch.delenv('OVPERF_PROFILE_FAST_JSON',raising=False)
    def unavailable(): raise AssertionError('optional dependency must not load')
    monkeypatch.setattr(profile_common,'_fast_json_reader',unavailable)
    assert profile_common._json_loads('{"value":1}')=={'value':1}


@pytest.mark.parametrize('value',[
    {'<λ>':'\u2028 &\u2029 \b\t\n\r\f \u0000','big':10**100,'negative':-10**100},
    {'value':-0.0},{'value':1e-5},{'value':float('nan')},
    {'value':[1,2]},{'value':{'label':'λ'}},{1:'integer key'},
    {'\uffff':'\U00010000','\U00010000':'\uffff'},
])
def test_optional_flat_writing_is_byte_identical(enabled,monkeypatch,value):
    from ovperf.hot_path_v3 import safe_json
    actual=safe_json(value)
    monkeypatch.delenv('OVPERF_PROFILE_FAST_JSON')
    assert actual==safe_json(value)


def test_default_writer_does_not_load_optional_dependency(monkeypatch):
    from ovperf.hot_path_v3 import safe_json
    monkeypatch.delenv('OVPERF_PROFILE_FAST_JSON',raising=False)
    monkeypatch.setattr(profile_common,'_fast_json_writer',lambda:pytest.fail('optional encoder loaded'))
    assert safe_json({'value':1})==b'{"value":1}'


def test_flat_encoder_preserves_random_unicode_and_integer_bytes(enabled,monkeypatch):
    from ovperf.hot_path_v3 import safe_json
    rng=random.Random(194)
    for i in range(1000):
        text=''.join(chr(rng.choice([0,8,9,10,13,34,38,60,62,0x2028,0x2029,0x03bb,0x10000,0x10ffff])) for _ in range(30))
        value={'id':str(i),'label':text,'count':rng.randrange(-10**100,10**100),'none':None,'flag':bool(i%2)}
        actual=safe_json(value)
        monkeypatch.setenv('OVPERF_PROFILE_FAST_JSON','0');expected=safe_json(value)
        monkeypatch.setenv('OVPERF_PROFILE_FAST_JSON','1');assert actual==expected



def test_raw_python_surrogate_uses_standard_parser_fallback(enabled):
    raw='"'+chr(0xd800)+'"'
    assert profile_common._json_loads(raw)==json.loads(raw)


@pytest.mark.parametrize('value',[
    {'frames':[{'label':'<&\u2028λ','line':12,'complete':False}], 'prefix':['a','b']},
    {'nested':{'\uffff':'\U00010000','\U00010000':'\uffff'},'huge':[10**100]},
    {'nested':[{'float':-0.0},1e-5,float('nan')]},
    [None,True,False,{'empty':[],'null':None,'control':'\x00\b\n'}],
])
def test_nested_encoding_matches_reference_generator_and_validator(enabled,monkeypatch,value):
    from ovperf.hot_path_v3 import safe_json
    from ovperf.profile_validation_v3 import _safe_json, _page_size
    actual=safe_json(value)
    assert _safe_json(value).encode()==actual
    assert _page_size(value)==len(b'globalThis.OVPERF_HOT_PATH_V3();\n')+len(actual)
    monkeypatch.delenv('OVPERF_PROFILE_FAST_JSON')
    assert actual==safe_json(value)


def test_nested_cycle_preserves_reference_failure(enabled):
    from ovperf.hot_path_v3 import safe_json
    value=[];value.append(value)
    with pytest.raises(ValueError,match='Circular'):safe_json(value)


@pytest.mark.parametrize('value',[{'key':'<λ>&\u2028\u2029'}, {'value':10**100},
    {'value':1.0}, {'value':-0.0}, {'value':float('nan')}, {'value':float('inf')},
    {1:'integer key'}, {'value':(1,2)}, '\ud800'])
def test_scratch_json_text_preserves_reference_spelling_and_surrogates(enabled,value):
    from ovperf.hot_path_v3 import encoded
    assert encoded(value)==json.dumps(value,ensure_ascii=False,separators=(',',':'),sort_keys=True)
