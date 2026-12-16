from preprocessing import preprocess_text as p

for a, b in [("gateau", "gâteau"), ("impots", "impôts"), ("reseau", "réseau"), ("deces", "décès")]:
    print(a, p(a), "|", b, p(b), "| identiques :", p(a) == p(b))

print("thé the ->", p("thé the"))