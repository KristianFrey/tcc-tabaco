"""Nível 3: concordância entre os 3 instrutores e os modelos nas 30 fotos do formulário.

Não treina nem muda nada: usa as previsões congeladas em 04/11, antes das respostas
(results/campo/previsoes_instrutores.csv, conferidas pelo SHA-256). A pergunta P1 do
formulário é a foto F01, a P2 é a F02, e assim por diante.

Respostas (data/respostas_formulario.csv, exportação do Google Forms, uma linha por instrutor):
  - classe do TLA: fica como está;
  - "Outro" com o agente causal: vira a classe do TLA (cercosporiose -> olho-de-rã;
    alternaria -> mancha-marrom; complexo das murchas (Phytophthora) -> canela-preta);
  - sem classe do TLA, mas com grupo da Tabela 1: entra só no grupo. "Manchas bacterianas"
    (não vira queima bacteriana) -> Bactéria; "Virose" -> Vírus; "Excesso de N" e
    "Fitotoxidade por herbicidas" -> Não parasitários (seção 2.2: distúrbio sem participação
    de patógeno); "Phytium" (Pythium) -> Fungos e oomicetos;
  - o resto fica fora do TLA, com o próprio nome.

Três níveis: saudável x doente (tudo o que não é "Saudável" é doente), grupo da Tabela 1
(src.classe.GRUPOS_TABELA1) e doença exata. Gabarito: o rótulo dado por pelo menos 2 dos 3
instrutores. Os acertos dos modelos contam só as fotos com gabarito dentro do TLA.

Regra de resposta (src/resposta.py, limiar 0,7) só com o modelo final. Ela precisa das 16
probabilidades, e o arquivo congelado guarda só as 3 maiores. Por isso as probabilidades do
modelo final são recalculadas com os mesmos modelos e o mesmo preparo das fotos
(scripts/campo_prever_modelos.py, sem espelhamento), e o script para se o top-3 não bater
com o arquivo congelado. A resposta com a doença é comparada ao gabarito da doença exata;
a resposta com o grupo, ao gabarito do grupo.

Saída: results/tabelas/campo_concordancia.md. A lista das respostas da regra (foto, resposta,
nível, gabarito e se acertou) só aparece na tela.

Uso:
    python scripts/campo_concordancia.py
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from campo_prever_modelos import MODELOS, listar, preparar_fotos  # noqa: E402
from src.classe import CLASSES_CURTO, GRUPO_DA_CLASSE, GRUPOS_TABELA1  # noqa: E402
from src.config import DATA_DIR, RESULTS_DIR  # noqa: E402
from src.previsao import carregar_modelos, media_softmax  # noqa: E402
from src.resposta import responder  # noqa: E402

RESPOSTAS = DATA_DIR / "respostas_formulario.csv"
FOTOS = DATA_DIR / "fotos_formulario"
PREVISOES = RESULTS_DIR / "campo" / "previsoes_instrutores.csv"
SHA256_PREVISOES = "c706b16147b45429fe6920596181c06fce902d86b01526e1e87b45f4cf34052f"
SAIDA = RESULTS_DIR / "tabelas" / "campo_concordancia.md"
LIMIAR = 0.7

# Respostas em "Outro", em minúsculas e sem espaços nas pontas, como o instrutor escreveu
AGENTE_PARA_CLASSE = {
    "cercosporiose": "Olho-de-rã",
    "alternaria": "Mancha-marrom",
    "complexo das murchas (phythofera)": "Canela-preta",
}
GRUPO_FORA_DO_TLA = {
    "manchas bacterianas": "Bactéria",
    "manchas bacterianas (xanthomonas e pseudomonas)": "Bactéria",
    "virose": "Vírus",
    "excesso de n": "Não parasitários",
    "fitoxidade por herbicidas": "Não parasitários",  # escrito assim no formulário
    "fitotoxidade por herbicidas": "Não parasitários",
    "phytium": "Fungos e oomicetos",  # Pythium, um oomiceto
}
ID_DA_CLASSE = {nome: int(i) for i, nome in CLASSES_CURTO.items()}
NOME_MINUSCULO = {nome.lower(): nome for nome in ID_DA_CLASSE}
GRUPOS_TLA = set(GRUPOS_TABELA1)
NIVEIS = ("Saudável x doente", "Grupo (Tabela 1)", "Doença exata")


def virgula(x: float, casas: int) -> str:
    return f"{x:.{casas}f}".replace(".", ",")


def rotulos(resposta: str) -> tuple[str, str, str]:
    """Os rótulos de uma resposta nos três níveis: (saudável x doente, grupo, doença exata)."""
    texto = resposta.strip()
    chave = texto.lower()
    classe = AGENTE_PARA_CLASSE.get(chave) or NOME_MINUSCULO.get(chave)
    if classe:
        grupo = GRUPO_DA_CLASSE[ID_DA_CLASSE[classe]]
    else:  # fora do TLA: a doença fica com o nome escrito; o grupo, só nos casos combinados
        classe, grupo = texto, GRUPO_FORA_DO_TLA.get(chave, texto)
    return ("Saudável" if classe == "Saudável" else "Doente"), grupo, classe


def rotulos_do_modelo(classe: str) -> tuple[str, str, str]:
    return ("Saudável" if classe == "Saudável" else "Doente"), GRUPO_DA_CLASSE[ID_DA_CLASSE[classe]], classe


def maioria(votos: list[str]) -> tuple[str | None, int]:
    """O rótulo dado por pelo menos 2 instrutores (None se não houver) e quantos o deram."""
    contagem = pd.Series([v.lower() for v in votos]).value_counts()
    if contagem.iloc[0] < 2:
        return None, 1
    vencedor = next(v for v in votos if v.lower() == contagem.index[0])
    return vencedor, int(contagem.iloc[0])


def dentro_do_tla(rotulo: str, nivel: int) -> bool:
    return nivel == 0 or rotulo in (GRUPOS_TLA if nivel == 1 else ID_DA_CLASSE)


def ler_respostas() -> pd.DataFrame:
    """Uma linha por foto (F01..F30), uma coluna por instrutor, com o texto da resposta."""
    r = pd.read_csv(RESPOSTAS, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    perguntas = [c for c in r.columns if c.startswith("P") and " - " in c]
    numero = {c: int(c.split(" - ")[0][1:]) for c in perguntas}
    tab = r[perguntas].T
    tab.index = [f"F{numero[c]:02d}" for c in perguntas]
    tab.columns = [f"instrutor_{i + 1}" for i in range(len(r))]
    return tab.sort_index()


def ler_previsoes() -> pd.DataFrame:
    sha = hashlib.sha256(PREVISOES.read_bytes()).hexdigest()
    if sha != SHA256_PREVISOES:
        sys.exit(f"{PREVISOES} mudou depois de 04/11 (SHA-256 {sha}). A análise usa só o arquivo congelado.")
    p = pd.read_csv(PREVISOES)
    p.index = [Path(a).stem for a in p["arquivo"]]
    return p


def probabilidades_final(congelado: pd.DataFrame) -> np.ndarray:
    """As 16 probabilidades do modelo final, recalculadas e conferidas com o top-3 congelado."""
    caminhos = listar(FOTOS)
    assert [c.stem for c in caminhos] == list(congelado.index), "fotos diferentes das do arquivo congelado"
    modelos = carregar_modelos(MODELOS["final"])
    x = preparar_fotos(caminhos)[0]
    prob = media_softmax(modelos, x).numpy()
    ordem = np.argsort(-prob, axis=1, kind="stable")[:, :3]
    for k in range(3):
        nomes = [CLASSES_CURTO[str(c + 1)] for c in ordem[:, k]]
        valores = np.take_along_axis(prob, ordem[:, [k]], axis=1)[:, 0]
        if nomes != list(congelado[f"final_top{k + 1}"]) or not np.allclose(
                valores, congelado[f"final_prob_top{k + 1}"], atol=1e-4):
            sys.exit(f"O top-{k + 1} recalculado não bate com {PREVISOES.name}. Nada foi gravado.")
    return prob


def main() -> None:
    ## Carrega as respostas do formulário
    respostas = ler_respostas()
    ## Carrega a previsão do modelo
    prev = ler_previsoes()
    ## Verifica se são os mesmos IDs
    assert list(respostas.index) == list(prev.index), "as fotos das respostas e das previsões não batem"
    fotos = list(respostas.index)

    # Prepara as respostas para o gabarito por nível: doente x saudável, domínio de classe e classe.
    rot = {f: [rotulos(respostas.loc[f, c]) for c in respostas.columns] for f in fotos}
    # Prepara as respostas para o gabarito por nível: doente x saudável, domínio de classe e classe. No entanto retorna também a quantidade de respostas com aquela alternativa para ver se está apta a concordância
    gab = {f: [maioria([r[n] for r in rot[f]]) for n in range(3)] for f in fotos}
    # Prepara as respostas para o gabarito por nível: doente x saudável, domínio de classe e classe.
    modelo = {m: {f: rotulos_do_modelo(prev.loc[f, f"{m}_classe_prevista"]) for f in fotos}
              for m in MODELOS}

    ## Conta quantas tem maioria
    def contar(nivel: int, votos: int) -> str:  # votos = 1: sem maioria
        return f"{sum(gab[f][nivel][1] == votos for f in fotos)} de {len(fotos)}"

    ## Separa apenas as fotos que tem gabairto igual ao do TLA
    def gabarito_e_modelo(m: str, nivel: int) -> tuple[list, list]:
        """Gabarito e resposta do modelo nas fotos com gabarito dentro do TLA."""
        validas = [f for f in fotos if gab[f][nivel][0] and dentro_do_tla(gab[f][nivel][0], nivel)]
        return [gab[f][nivel][0] for f in validas], [modelo[m][f][nivel] for f in validas]

    ## Conta quantos o modelo acertou
    def acertos(m: str, nivel: int) -> str:
        real, previsto = gabarito_e_modelo(m, nivel)
        return f"{sum(r == p for r, p in zip(real, previsto))} de {len(real)}"

    def kappa(m: str, nivel: int) -> str:
        return virgula(cohen_kappa_score(*gabarito_e_modelo(m, nivel)), 2)

    linhas = {
        "Fotos em que os três concordaram": [contar(n, 3) for n in range(3)],
        "Fotos em que dois concordaram": [contar(n, 2) for n in range(3)],
        "Fotos sem maioria": [contar(n, 1) for n in range(3)],
        "Acertos do modelo final": [acertos("final", n) for n in range(3)],
        "Acertos do complementar": [acertos("complementar", n) for n in range(3)],
        "Kappa do modelo final": [kappa("final", n) for n in range(3)],
        "Kappa do complementar": [kappa("complementar", n) for n in range(3)],
    }
    md = ["| | " + " | ".join(NIVEIS) + " |", "|---|---|---|---|"]
    md += [f"| {nome} | " + " | ".join(valores) + " |" for nome, valores in linhas.items()]

    # Regra de resposta do modelo final: doença -> gabarito da doença; grupo -> gabarito do grupo
    prob = probabilidades_final(prev)
    lista = []
    for i, f in enumerate(fotos):
        r = responder(prob[i], LIMIAR)
        if r["nivel"] == "incerto":
            continue
        nivel = 2 if r["nivel"] == "classe" else 1
        g = gab[f][nivel][0]
        tem_gabarito = bool(g) and dentro_do_tla(g, nivel)
        lista.append({"foto": f, "resposta": r["resposta"], "nivel": r["nivel"],
                      "gabarito": g if tem_gabarito else "sem gabarito",
                      "acertou": ("sim" if r["resposta"] == g else "não") if tem_gabarito else "-"})
    lista = pd.DataFrame(lista)
    respondeu = len(lista)
    com_gabarito = int((lista["acertou"] != "-").sum())
    certas = int((lista["acertou"] == "sim").sum())
    md += ["", (f"Regra de resposta do modelo final (limiar {virgula(LIMIAR, 1)}): respondeu em {respondeu} "
                f"de {len(fotos)} fotos e acertou {certas} de {com_gabarito} (respostas com gabarito).")]

    SAIDA.parent.mkdir(exist_ok=True)
    SAIDA.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nRespostas da regra do modelo final:\n{lista.to_string(index=False)}")
    print(f"\nArquivo salvo: {SAIDA}")


if __name__ == "__main__":
    main()
