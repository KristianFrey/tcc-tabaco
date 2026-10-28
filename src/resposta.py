"""Regra de resposta do sistema (decidida em 15/10/2026; nível de grupo acrescentado no D11).

A partir das probabilidades das 16 classes de uma imagem:
  1. classe: a classe mais provável tem confiança >= limiar -> mostra a classe;
  2. grupo: senão, se o grupo de sintoma dessa classe (src.classe.GRUPOS_SINTOMA) soma
     probabilidade >= limiar -> mostra o grupo e as classes mais prováveis dentro dele;
  3. incerto: senão -> "não consegui identificar com segurança" + as 3 classes mais prováveis.
O mesmo limiar vale para os dois níveis e para "Saudável".
"""
import numpy as np

from src.classe import CLASSES_CURTO, GRUPO_DA_CLASSE, GRUPOS_SINTOMA

AVISO = "Resultado de apoio, não substitui o diagnóstico de um técnico."
INCERTO = ("Não consegui identificar com segurança. Tire uma foto de perto da lesão "
           "ou consulte o orientador técnico.")


def responder(prob: np.ndarray, limiar: float = 0.7, usar_grupo: bool = True) -> dict:
    """prob: vetor com as 16 probabilidades (índice 0 = classe 1).

    Devolve nivel ("classe", "grupo" ou "incerto"), resposta (texto curto), classes_aceitas
    (classes que a resposta cobre; vazio se incerto) e mensagem (texto para o usuário).
    """
    ordem = np.argsort(-prob) + 1  # classes da mais para a menos provável (1..16)
    top = int(ordem[0])
    nome = lambda c: CLASSES_CURTO[str(c)]  # noqa: E731
    if prob[top - 1] >= limiar:
        return {"nivel": "classe", "resposta": nome(top), "classes_aceitas": {top},
                "mensagem": f"{nome(top)}. {AVISO}"}
    grupo = GRUPO_DA_CLASSE[top]
    membros = GRUPOS_SINTOMA[grupo]
    if usar_grupo and len(membros) > 1 and prob[[c - 1 for c in membros]].sum() >= limiar:
        dentro = [int(c) for c in ordem if c in membros][:3]
        provaveis = ", ".join(nome(c) for c in dentro)
        return {"nivel": "grupo", "resposta": grupo, "classes_aceitas": set(membros),
                "mensagem": f"{grupo} (mais prováveis: {provaveis}). {AVISO}"}
    top3 = [nome(int(c)) for c in ordem[:3]]
    return {"nivel": "incerto", "resposta": "Incerto", "classes_aceitas": set(),
            "mensagem": f"{INCERTO} Possibilidades: {top3[0]}, {top3[1]} ou {top3[2]}."}
