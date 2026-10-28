"""Mapeamento das pastas do TLA (TV3) para os nomes das classes.

Fonte: Lin et al. (2024), Frontiers in Plant Science, Tabela 1.
Nomes em português definitivos (os mesmos usados no texto do TCC).
"""
CLASSES = {
    "1": "Queima bacteriana (Pseudomonas syringae pv. tabaci)",
    "2": "Mancha-marrom (Alternaria)",
    "3": "Olho-de-rã (Cercospora nicotianae)",
    "4": "Antracnose (Colletotrichum tabacum)",
    "5": "Mancha-alvo",
    "6": "Canela-preta (Phytophthora nicotianae)",
    "7": "Mosaico-do-fumo (TMV)",
    "8": "Mosaico-do-pepino (CMV)",
    "9": "Faixa-das-nervuras (PVY)",
    "10": "Vira-cabeça (TSWV)",
    "11": "Ozoniose (weather fleck)",
    "12": "Escaldadura (sunscald)",
    "13": "Anomalia genética",
    "14": "Traça-da-batata (Phthorimaea operculella)",
    "15": "Nematoides-das-galhas",
    "16": "Saudável",
}

# Nomes curtos para figuras e tabelas
CLASSES_CURTO = {
    "1": "Queima bacteriana",
    "2": "Mancha-marrom",
    "3": "Olho-de-rã",
    "4": "Antracnose",
    "5": "Mancha-alvo",
    "6": "Canela-preta",
    "7": "Mosaico-do-fumo",
    "8": "Mosaico-do-pepino",
    "9": "Faixa-das-nervuras",
    "10": "Vira-cabeça",
    "11": "Ozoniose",
    "12": "Escaldadura",
    "13": "Anomalia genética",
    "14": "Traça-da-batata",
    "15": "Nematoides-das-galhas",
    "16": "Saudável",
}
# D11 — grupos por tipo de sintoma visível, para a resposta em dois níveis (classe ou grupo).
# Definidos antes de olhar o resultado no campo, pelo aspecto do sintoma na folha:
# lesões localizadas na lâmina; mosaico/clareamento/necrose de nervuras (viroses);
# danos de clima; rastros de praga. Classes com sintoma próprio ficam sozinhas.
GRUPOS_SINTOMA = {
    "Manchas nas folhas": [1, 2, 3, 4, 5],
    "Virose": [7, 8, 9, 10],
    "Dano de clima (ozônio ou sol)": [11, 12],
    "Rastro de praga": [14, 15],
    "Canela-preta": [6],
    "Anomalia genética": [13],
    "Saudável": [16],
}
GRUPO_DA_CLASSE = {c: g for g, cs in GRUPOS_SINTOMA.items() for c in cs}
