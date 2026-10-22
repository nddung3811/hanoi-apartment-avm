"""Audit exact monetary-role examples without data/model execution."""
import ast,hashlib,importlib.util,json,re,unicodedata
from pathlib import Path
root=Path(__file__).resolve().parents[1]
script=root/'scripts/design_data_cleaning_v2.py'
tree=ast.parse(script.read_text(encoding='utf8'))
sp=importlib.util.spec_from_file_location('normalizer',root/'experiments/scraping/normalize_batdongsan_units.py')
norm=importlib.util.module_from_spec(sp);sp.loader.exec_module(norm)
nodes=[n for n in tree.body if (isinstance(n,ast.FunctionDef) and n.name in {'fold','amounts'}) or (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in {'PAY','PAY_DIRECT','RENT','RENT_DIRECT','PER_AREA','FULL','MONEY_RE'} for t in n.targets))]
env={'re':re,'unicodedata':unicodedata,'norm':norm}
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(script),'exec'),env)
fixtures=[
('Căn 65m²: Chỉ thanh toán 825 triệu.',825000000,'NON_TOTAL_PAYMENT'),
('Căn 65m² tổng giá 3,3 tỷ; trả trước 825 triệu.',825000000,'NON_TOTAL_PAYMENT'),
('Căn 65m² trả trước 825 triệu; giá bán 3,3 tỷ.',3300000000,'EXPLICIT_TOTAL'),
('Căn 65m² thanh toán 100% tổng giá 3,3 tỷ.',3300000000,'EXPLICIT_TOTAL'),
('Căn 52m² cho thuê 12 triệu/tháng.',12000000,'RENT_OR_YIELD'),
('Đơn giá 50 triệu/m².',50000000,'UNIT_PRICE'),
('Giá từ 2 tỷ.',2000000000,'FROM_PRICE'),
('Căn 52m² giá 2 tỷ 850.',2850000000,'EXPLICIT_TOTAL'),
('Căn 80m² giá 3,2 tỷ.',3200000000,'EXPLICIT_TOTAL')]
results=[]
for text,value,role in fixtures:
    actual=env['amounts'](text)
    assert any(m['value']==value and m['role']==role for m in actual),(text,actual)
    results.append({'text':text,'selected_amount':value,'expected_role':role,'observed':actual})
receipt={'status':'PASS','candidate_code_sha256':hashlib.sha256(script.read_bytes()).hexdigest(),'fixtures':results,
         'existing_row_tuple_plain_payment':norm._row_tuple('Căn 2PN 65m²: Chỉ thanh toán 825 triệu (chia thành 6 tháng thanh toán).',1),
         'existing_price_regex_period_example_matches':[m.group(0) for m in norm.PRICE_RE.finditer('825 triệu.')],
         'candidate_money_regex_period_example_matches':[m['mention'] for m in env['amounts']('825 triệu.')]}
out=root/'reports/avm/data_cleaning_v2_design_20261014/parser_role_regression_receipt.json'
out.write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf8')
print('MONETARY_ROLE_AUDIT_PASS',len(results))
