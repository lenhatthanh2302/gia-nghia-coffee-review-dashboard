"""Nhan tay 150 review mau (SP=khong gian, ST=thai do nhan vien, SPD=toc do phuc vu, DR=do uong/do an,
PR=gia, HY=ve sinh/co so vat chat, PK=do xe, LC=vi tri). +1 khen, -1 che, 0 = lan lon/trung tinh.
Quy tac: 'ok/on/phai chang' = +1; 'duoc/tam/binh thuong' = 0; ca +1 va -1 trong cung khia canh = 0.
Nguoi gan nhan: Claude (doc tung review) - KHONG phai chuyen gia con nguoi; Thanh nen kiem tra mau."""
from pathlib import Path
import pandas as pd
L = {
1:"SP+",2:"SP+",3:"ST-",4:"",5:"DR+ SP+",6:"SPD- ST-",7:"",8:"DR+ ST+ SP+",9:"ST- SPD-",10:"SP+",
11:"DR+ PR+ ST+",12:"DR+ ST+ SP+ PK+ LC+",13:"ST-",14:"HY- DR0 SP+",15:"DR0 ST-",16:"SP+",17:"SP+",
18:"SP+ DR+ PR+",19:"ST-",20:"SPD- ST-",21:"",22:"DR+",23:"DR0 SP0",24:"DR+",25:"SP+ DR0 PR+",26:"",
27:"LC+ ST+",28:"ST+ DR+",29:"",30:"DR+ PR+ SP+",31:"SP+",32:"DR0 SP+",33:"",34:"DR+ PR+ SP+",35:"DR+",
36:"LC+ PK- DR- PR- SP-",37:"ST-",38:"ST-",39:"DR-",40:"DR+",41:"",42:"",43:"DR+",44:"ST+ DR+",45:"",
46:"ST-",47:"SP- DR- PR+",48:"SP+ SPD-",49:"SP+ LC+",50:"ST-",51:"ST- SPD-",52:"SP+ ST-",53:"ST+",54:"DR-",
55:"DR+ ST+ SP+",56:"DR+ ST+",57:"DR+ ST+ HY+",58:"SP0",59:"ST-",60:"DR-",61:"DR-",62:"ST+ DR+",
63:"SP+ ST+ DR+",64:"ST+",65:"",66:"ST-",67:"SP+ LC+",68:"PR- DR- HY-",69:"PR-",70:"DR+ SP+ ST+",
71:"DR+ SP+",72:"DR+ ST-",73:"",74:"ST-",75:"SP+",
76:"PR+ DR+",77:"SP0",78:"DR-",79:"DR0",80:"SP+",81:"DR+ SP+",82:"SP+ ST+",83:"SP+",84:"SPD-",
85:"DR+ SP+ ST-",86:"SP+",87:"",88:"ST-",89:"SP+",90:"SP+",91:"SP+ DR+ ST+",92:"",93:"DR+",94:"DR+ ST-",
95:"SP+ ST+",96:"ST+",97:"DR- LC+",98:"HY-",99:"DR+",100:"ST+",101:"DR+",102:"SP+",103:"DR+ PR+",
104:"ST- DR0",105:"PR-",106:"",107:"",108:"SP+ SPD-",109:"SP+",110:"DR+ SP+",111:"SP+ ST+",112:"DR+ ST+",
113:"SP+ PR+",114:"SP- DR- PR- HY-",115:"SP+ DR+ ST+ SPD+",116:"DR-",117:"SPD- DR-",118:"SP+",
119:"SP0 ST+ DR+",120:"",121:"DR-",122:"",123:"",124:"LC+ SP+",125:"SP+",126:"DR0",127:"PR+ SP+ HY+",
128:"",129:"SP+ PR+",130:"SP+ DR+ ST-",131:"DR+ ST-",132:"HY-",133:"ST-",134:"",135:"SP+",136:"ST-",
137:"PR+",138:"SP+ SPD+ DR+ PR+",139:"ST-",140:"DR+ ST+",141:"PR- ST-",142:"ST+",143:"SP+",144:"SP+",
145:"ST-",146:"SP+",147:"PR- DR+",148:"",149:"LC+",150:"ST-"}
A = ["SP","ST","SPD","DR","PR","HY","PK","LC"]
rows = []
for vid, s in L.items():
    d = {"vid": vid, **{a: None for a in A}}
    for tok in s.split():
        d[tok[:-1] if tok[-1] in "+-" else tok[:-1]] = {"+":1,"-":-1,"0":0}[tok[-1]]
    rows.append(d)
out = pd.DataFrame(rows)
assert len(out) == 150 and out.vid.is_unique
root = Path(__file__).resolve().parents[1]
out.to_csv(root/"01_data/processed/validation_labels_150.csv", index=False)
print((out[A].notna().sum()).to_string()); print(out[A].apply(lambda c:c.value_counts()).fillna(0).astype(int).to_string())
