"""Nomes das 16 classes do TLA e grupos de sintoma.

As pastas do TLA são numeradas como na tabela de Lin et al. (2024). Os nomes em português
são os da Tabela 1 do texto.
"""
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
# Grupos da Tabela 1 do texto, usados na resposta em dois níveis (classe ou grupo; ver
# src/resposta.py) e na análise de campo. Substituíram GRUPOS_SINTOMA em 11/11/2026, depois de
# ver os resultados de campo, para o texto ter um único agrupamento.
GRUPOS_TABELA1 = {
    "Bactéria": [1],
    "Fungos e oomicetos": [2, 3, 4, 5, 6],
    "Vírus": [7, 8, 9, 10],
    "Não parasitários": [11, 12, 13],
    "Pragas": [14, 15],
    "Saudável": [16],
}
GRUPO_DA_CLASSE = {c: g for g, cs in GRUPOS_TABELA1.items() for c in cs}

# Histórico: o plano anterior, não usado mais. Grupos por tipo de sintoma visível, definidos
# antes de olhar o campo, pelo aspecto do sintoma: lesões localizadas na lâmina;
# mosaico/clareamento/necrose de nervuras (viroses); danos de clima; rastros de praga.
# Classes com sintoma próprio ficavam sozinhas.
GRUPOS_SINTOMA = {
    "Manchas nas folhas": [1, 2, 3, 4, 5],
    "Virose": [7, 8, 9, 10],
    "Dano de clima (ozônio ou sol)": [11, 12],
    "Rastro de praga": [14, 15],
    "Canela-preta": [6],
    "Anomalia genética": [13],
    "Saudável": [16],
}
