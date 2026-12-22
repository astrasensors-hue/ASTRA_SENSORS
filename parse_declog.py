import sys, pdfplumber, pandas as pd
rows=[]
with pdfplumber.open(sys.argv[1]) as pdf:
    for i,p in enumerate(pdf.pages):
        for t in p.extract_tables():
            for r in t:
                if r and r[0] and r[0].startswith('Timestamp'): continue
                rows.append(r)
df=pd.DataFrame(rows)
df.to_csv(sys.argv[2],index=False)
print(df.shape); print(df.head(10).to_string())
