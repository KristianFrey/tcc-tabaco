"""Interface local para mostrar o modelo funcionando: escolhe uma foto e vê a resposta.

Abre uma página no navegador, só neste computador (http://127.0.0.1:8000). A foto segue o
mesmo caminho de scripts/prever_pasta.py:
  1. src.previsao.preparar_foto_campo: orientação EXIF, foto em pé girada 90°, recorte 3:2;
  2. transformação de avaliação do treino (336 x 224 e normalização);
  3. média dos 5 modelos do experimento, sobre a foto e as versões espelhadas (TTA);
  4. regra de resposta de src/resposta.py: classe, grupo da Tabela 1 ou incerto (limiar 0,7).

As fotos de data/fotos_formulario aparecem como exemplos, se a pasta existir. Nada é gravado:
a foto enviada fica só na memória. O modelo final é carregado ao abrir; o complementar, na
primeira vez em que for escolhido (cada carga leva de alguns segundos a 1 minuto e meio).

Uso:
    python scripts/interface.py
    python scripts/interface.py --porta 8001 --sem-navegador
Um endereço como http://127.0.0.1:8000/?exemplo=F10.jpg&modelo=complementar já abre a página
com essa foto de exemplo analisada.
"""
import argparse
import base64
import io
import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import UnidentifiedImageError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from campo_prever_modelos import MODELOS  # noqa: E402
from src.classe import CLASSES_CURTO, GRUPO_DA_CLASSE, GRUPOS_TABELA1  # noqa: E402
from src.config import DATA_DIR  # noqa: E402
from src.previsao import carregar_modelos, media_softmax_espelhada, preparar_foto_campo  # noqa: E402
from src.resposta import responder  # noqa: E402
from src.transforms import transformacoes  # noqa: E402

PASTA_EXEMPLOS = DATA_DIR / "fotos_formulario"
EXTENSOES = {".jpg", ".jpeg", ".png"}
LIMIAR = 0.7
TAMANHO_MAXIMO = 30 * 1024 * 1024  # 30 MB por foto
TRANSFORMACAO = transformacoes(treino=False)
_carregados: dict[str, list] = {}
# O servidor atende vários pedidos ao mesmo tempo (as miniaturas não esperam uma análise),
# mas carregar modelo e analisar foto acontecem um de cada vez.
_uma_analise_por_vez = threading.Lock()


def modelos(nome: str) -> list:
    if nome not in _carregados:
        print(f"Carregando o modelo {nome}...")
        _carregados[nome] = carregar_modelos(MODELOS[nome])
    return _carregados[nome]


def exemplos() -> list[str]:
    if not PASTA_EXEMPLOS.is_dir():
        return []
    return sorted(f.name for f in PASTA_EXEMPLOS.iterdir() if f.suffix.lower() in EXTENSOES)


def prever(dados: bytes, nome_modelo: str) -> dict:
    """Classifica uma foto e devolve a resposta da regra, as 5 classes mais prováveis e o recorte."""
    img, largura, altura, girada = preparar_foto_campo(io.BytesIO(dados))
    with _uma_analise_por_vez:
        prob = media_softmax_espelhada(modelos(nome_modelo), TRANSFORMACAO(img).unsqueeze(0))[0].numpy()
    r = responder(prob, LIMIAR)
    ordem = np.argsort(-prob) + 1  # classes 1..16, da mais provável para a menos provável
    grupo = GRUPO_DA_CLASSE[int(ordem[0])]
    vista = img.copy()
    vista.thumbnail((720, 480))
    buf = io.BytesIO()
    vista.save(buf, "JPEG", quality=85)
    return {
        "nivel": r["nivel"],
        "resposta": r["resposta"],
        "mensagem": r["mensagem"],
        "top": [{"classe": CLASSES_CURTO[str(c)], "grupo": GRUPO_DA_CLASSE[int(c)],
                 "prob": float(prob[c - 1])} for c in ordem[:5]],
        "grupo": grupo,
        "classes_do_grupo": len(GRUPOS_TABELA1[grupo]),
        "soma_grupo": float(prob[[c - 1 for c in GRUPOS_TABELA1[grupo]]].sum()),
        "limiar": LIMIAR,
        "modelo": nome_modelo,
        "girada": bool(girada),
        "tamanho_original": [largura, altura],
        "recorte": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"),
    }


class Pagina(BaseHTTPRequestHandler):
    def responder_bytes(self, codigo: int, corpo: bytes, tipo: str) -> None:
        self.send_response(codigo)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(corpo)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(corpo)

    def responder_json(self, codigo: int, dados: dict) -> None:
        self.responder_bytes(codigo, json.dumps(dados, ensure_ascii=False).encode("utf-8"),
                             "application/json; charset=utf-8")

    def do_GET(self) -> None:
        caminho = urlparse(self.path).path
        if caminho == "/":
            self.responder_bytes(200, HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif caminho == "/exemplos":
            self.responder_json(200, {"exemplos": exemplos()})
        elif caminho.startswith("/exemplo/") and caminho[len("/exemplo/"):] in exemplos():
            arquivo = PASTA_EXEMPLOS / caminho[len("/exemplo/"):]
            tipo = "image/png" if arquivo.suffix.lower() == ".png" else "image/jpeg"
            self.responder_bytes(200, arquivo.read_bytes(), tipo)
        else:
            self.responder_json(404, {"erro": "Endereço não encontrado."})

    def do_POST(self) -> None:
        url = urlparse(self.path)
        if url.path != "/prever":
            self.responder_json(404, {"erro": "Endereço não encontrado."})
            return
        consulta = parse_qs(url.query)
        nome_modelo = consulta.get("modelo", ["final"])[0]
        if nome_modelo not in MODELOS:
            self.responder_json(400, {"erro": f"Modelo desconhecido: {nome_modelo}"})
            return
        exemplo = consulta.get("exemplo", [""])[0]
        if exemplo:
            if exemplo not in exemplos():
                self.responder_json(400, {"erro": "Foto de exemplo não encontrada."})
                return
            dados = (PASTA_EXEMPLOS / exemplo).read_bytes()
        else:
            tamanho = int(self.headers.get("Content-Length", 0))
            if tamanho == 0 or tamanho > TAMANHO_MAXIMO:
                self.responder_json(400, {"erro": "Envie uma foto de até 30 MB."})
                return
            dados = self.rfile.read(tamanho)
        try:
            self.responder_json(200, prever(dados, nome_modelo))
        except (UnidentifiedImageError, OSError):
            self.responder_json(400, {"erro": "Não consegui abrir a foto. Use JPG ou PNG."})

    def log_message(self, formato: str, *args) -> None:  # sem uma linha no terminal por pedido
        pass


HTML = """<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Folhas de tabaco</title>
<style>
  :root {
    --fundo: #f4f6f1; --cartao: #ffffff; --texto: #1d2a1f; --suave: #5d6b5f; --borda: #d9e0d6;
    --verde: #2f7d43; --verde-claro: #e3f1e6; --ambar: #a86a00; --ambar-claro: #fbf0dc;
    --cinza: #5d6470; --cinza-claro: #eceef1; --barra: #9fc4a8; --barra-top: #2f7d43;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --fundo: #131814; --cartao: #1c231d; --texto: #e6ece6; --suave: #a3b0a5; --borda: #2f3a31;
      --verde: #6cc584; --verde-claro: #1f3324; --ambar: #f0b75a; --ambar-claro: #3a2e18;
      --cinza: #b5bcc6; --cinza-claro: #2a2f36; --barra: #3f6b4a; --barra-top: #6cc584;
    }
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--fundo); color: var(--texto);
         font: 16px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
  main { max-width: 1100px; margin: 0 auto; padding: 24px 16px 48px; }
  h1 { font-size: 1.6rem; margin: 0 0 4px; }
  .sub { color: var(--suave); margin: 0 0 20px; }
  .grade { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.3fr); gap: 20px; }
  @media (max-width: 820px) { .grade { grid-template-columns: 1fr; } }
  .cartao { background: var(--cartao); border: 1px solid var(--borda); border-radius: 14px; padding: 18px; }
  .soltar { display: block; border: 2px dashed var(--borda); border-radius: 12px; padding: 28px 16px; text-align: center;
            cursor: pointer; color: var(--suave); transition: border-color .15s, background .15s; }
  .soltar:hover, .soltar.ativo { border-color: var(--verde); background: var(--verde-claro); }
  .soltar strong { color: var(--texto); display: block; font-size: 1.05rem; }
  .modelos { display: flex; gap: 8px; margin: 16px 0 4px; flex-wrap: wrap; }
  .modelos label { border: 1px solid var(--borda); border-radius: 999px; padding: 6px 14px; cursor: pointer; }
  .modelos input { margin-right: 6px; accent-color: var(--verde); }
  .modelos label:has(input:checked) { border-color: var(--verde); background: var(--verde-claro); }
  h2 { font-size: 1rem; margin: 18px 0 8px; }
  .miniaturas { display: grid; grid-template-columns: repeat(auto-fill, minmax(64px, 1fr)); gap: 6px; }
  .miniaturas button { padding: 0; border: 2px solid transparent; border-radius: 8px; background: none;
                       cursor: pointer; position: relative; }
  .miniaturas button.escolhida { border-color: var(--verde); }
  .miniaturas img { width: 100%; aspect-ratio: 1; object-fit: cover; border-radius: 6px; display: block; }
  .miniaturas span { position: absolute; left: 3px; bottom: 3px; font-size: .7rem; background: rgba(0,0,0,.6);
                     color: #fff; padding: 0 4px; border-radius: 4px; }
  .vazio { color: var(--suave); text-align: center; padding: 48px 8px; }
  .foto { width: 100%; border-radius: 10px; display: block; }
  .legenda { color: var(--suave); font-size: .85rem; margin: 6px 0 14px; }
  .selo { display: inline-block; font-size: .8rem; font-weight: 600; padding: 2px 10px; border-radius: 999px; }
  .classe .selo { background: var(--verde-claro); color: var(--verde); }
  .grupo .selo { background: var(--ambar-claro); color: var(--ambar); }
  .incerto .selo { background: var(--cinza-claro); color: var(--cinza); }
  .resposta { font-size: 1.7rem; font-weight: 700; margin: 6px 0 2px; }
  .mensagem { margin: 4px 0 0; }
  .explica { color: var(--suave); font-size: .9rem; margin: 6px 0 0; }
  .barras { margin-top: 16px; }
  .linha { display: grid; grid-template-columns: 11rem 1fr 3.4rem; gap: 10px; align-items: center; margin: 6px 0; }
  @media (max-width: 480px) { .linha { grid-template-columns: 8rem 1fr 3rem; } }
  .nome { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .nome small { color: var(--suave); display: block; font-size: .75rem; }
  .trilho { position: relative; height: 12px; background: var(--cinza-claro); border-radius: 6px; }
  .preenche { height: 100%; border-radius: 6px; background: var(--barra); }
  .linha:first-child .preenche { background: var(--barra-top); }
  .limiar { position: absolute; top: -4px; bottom: -4px; width: 2px; background: var(--texto); opacity: .55; }
  .pct { text-align: right; font-variant-numeric: tabular-nums; }
  .nota { color: var(--suave); font-size: .8rem; margin-top: 10px; }
  .erro { color: #c0392b; }
  .carregando { opacity: .5; pointer-events: none; }
</style>
</head>
<body>
<main>
  <h1>Doenças em folhas de tabaco</h1>
  <p class="sub">Escolha uma foto de folha. O modelo responde com a doença, com o grupo da Tabela 1 ou diz que não conseguiu identificar.</p>
  <div class="grade">
    <section class="cartao">
      <label class="soltar" id="soltar">
        <strong>Clique para escolher uma foto</strong>
        ou arraste a foto para cá (JPG ou PNG)
        <input type="file" id="arquivo" accept="image/jpeg,image/png" hidden>
      </label>
      <div class="modelos" role="radiogroup" aria-label="Modelo">
        <label><input type="radio" name="modelo" value="final" checked>Modelo final</label>
        <label><input type="radio" name="modelo" value="complementar">Modelo complementar</label>
      </div>
      <div id="blocoExemplos" hidden>
        <h2>Fotos do formulário dos instrutores</h2>
        <div class="miniaturas" id="miniaturas"></div>
      </div>
    </section>
    <section class="cartao" id="resultado" aria-live="polite">
      <p class="vazio">O resultado aparece aqui.</p>
    </section>
  </div>
</main>
<script>
const resultado = document.getElementById("resultado");
const soltar = document.getElementById("soltar");
const arquivo = document.getElementById("arquivo");
let ultima = null;  // {exemplo} ou {arquivo}

const pct = p => (100 * p).toLocaleString("pt-BR", {maximumFractionDigits: 1}) + "%";
const modelo = () => document.querySelector("input[name=modelo]:checked").value;
const SELOS = {classe: "Doença identificada", grupo: "Grupo identificado", incerto: "Não identificado com segurança"};

function escapar(t) {
  return String(t).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
}

async function analisar(escolha) {
  ultima = escolha;
  document.querySelectorAll(".miniaturas button").forEach(b =>
    b.classList.toggle("escolhida", b.dataset.nome === escolha.exemplo));
  resultado.classList.add("carregando");
  resultado.innerHTML = '<p class="vazio">Analisando a foto' +
    (modelo() === "complementar" ? " (na primeira vez, o modelo complementar demora para carregar)" : "") + "...</p>";
  try {
    const url = "/prever?modelo=" + modelo() + (escolha.exemplo ? "&exemplo=" + encodeURIComponent(escolha.exemplo) : "");
    const r = await fetch(url, {method: "POST", body: escolha.arquivo || null});
    const d = await r.json();
    if (!r.ok) throw new Error(d.erro || "Erro ao analisar a foto.");
    mostrar(d, escolha.exemplo || escolha.arquivo.name);
  } catch (e) {
    resultado.innerHTML = '<p class="vazio erro">' + escapar(e.message) + "</p>";
  } finally {
    resultado.classList.remove("carregando");
  }
}

function mostrar(d, nome) {
  let explica;
  if (d.nivel === "classe") {
    explica = "A doença mais provável chegou a " + pct(d.limiar) + " de confiança ou mais.";
  } else if (d.nivel === "grupo") {
    explica = "Nenhuma doença chegou a " + pct(d.limiar) + ", mas as doenças do grupo " + d.grupo +
              " somam " + pct(d.soma_grupo) + ".";
  } else {
    explica = "Nenhuma doença chegou a " + pct(d.limiar) + (d.classes_do_grupo > 1
      ? ", e as doenças do grupo " + d.grupo + " somam só " + pct(d.soma_grupo) + "."
      : ". O grupo " + d.grupo + " tem uma classe só, então não há resposta por grupo.");
  }
  const barras = d.top.map(t =>
    '<div class="linha"><div class="nome">' + escapar(t.classe) + "<small>" + escapar(t.grupo) + "</small></div>" +
    '<div class="trilho"><div class="preenche" style="width:' + (100 * t.prob).toFixed(1) + '%"></div>' +
    '<div class="limiar" style="left:' + (100 * d.limiar) + '%" title="limiar de ' + pct(d.limiar) + '"></div></div>' +
    '<div class="pct">' + pct(t.prob) + "</div></div>").join("");
  resultado.innerHTML =
    '<img class="foto" src="' + d.recorte + '" alt="Foto analisada">' +
    '<p class="legenda">' + escapar(nome) + " · recorte 3:2 que o modelo analisou" +
    (d.girada ? " (a foto estava em pé e foi deitada)" : "") + "</p>" +
    '<div class="' + d.nivel + '"><span class="selo">' + SELOS[d.nivel] + "</span>" +
    '<div class="resposta">' + escapar(d.resposta) + "</div></div>" +
    '<p class="mensagem">' + escapar(d.mensagem) + "</p>" +
    '<p class="explica">' + escapar(explica) + "</p>" +
    '<div class="barras">' + barras + "</div>" +
    '<p class="nota">As 5 doenças mais prováveis. A linha escura marca o limiar de ' + pct(d.limiar) +
    ". Modelo " + escapar(d.modelo) + ": média de 5 modelos, com a foto e as versões espelhadas.</p>";
}

arquivo.addEventListener("change", () => arquivo.files[0] && analisar({arquivo: arquivo.files[0]}));
soltar.addEventListener("dragover", e => { e.preventDefault(); soltar.classList.add("ativo"); });
soltar.addEventListener("dragleave", () => soltar.classList.remove("ativo"));
soltar.addEventListener("drop", e => {
  e.preventDefault(); soltar.classList.remove("ativo");
  if (e.dataTransfer.files[0]) analisar({arquivo: e.dataTransfer.files[0]});
});
document.querySelectorAll("input[name=modelo]").forEach(r =>
  r.addEventListener("change", () => ultima && analisar(ultima)));

fetch("/exemplos").then(r => r.json()).then(d => {
  if (!d.exemplos.length) return;
  document.getElementById("blocoExemplos").hidden = false;
  document.getElementById("miniaturas").innerHTML = d.exemplos.map(n =>
    '<button type="button" data-nome="' + escapar(n) + '" title="' + escapar(n) + '">' +
    '<img loading="lazy" src="/exemplo/' + encodeURIComponent(n) + '" alt="' + escapar(n) + '">' +
    "<span>" + escapar(n.replace(/\\.[^.]+$/, "")) + "</span></button>").join("");
  document.querySelectorAll(".miniaturas button").forEach(b =>
    b.addEventListener("click", () => analisar({exemplo: b.dataset.nome})));
  // Miniatura que falhou (servidor ocupado ou reiniciando) tenta de novo, até 5 vezes
  document.querySelectorAll(".miniaturas img").forEach(img => {
    let tentativas = 0;
    img.addEventListener("error", () => {
      if (++tentativas > 5) return;
      setTimeout(() => { img.src = img.src.split("?")[0] + "?tentativa=" + tentativas; }, 1500 * tentativas);
    });
  });
  // Endereço com ?exemplo=F10.jpg (e &modelo=complementar) já abre com a foto analisada
  const pedido = new URLSearchParams(location.search);
  if (pedido.get("modelo") === "complementar") document.querySelector("input[value=complementar]").checked = true;
  if (pedido.get("exemplo")) analisar({exemplo: pedido.get("exemplo")});
});
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--porta", type=int, default=8000)
    ap.add_argument("--sem-navegador", action="store_true", help="não abre o navegador sozinho")
    args = ap.parse_args()

    modelos("final")  # carrega antes de abrir a página, para a primeira foto não demorar
    ThreadingHTTPServer.daemon_threads = True
    ThreadingHTTPServer.request_queue_size = 64
    try:
        servidor = ThreadingHTTPServer(("127.0.0.1", args.porta), Pagina)
    except OSError:
        sys.exit(f"A porta {args.porta} está ocupada. Tente: python scripts/interface.py --porta {args.porta + 1}")
    endereco = f"http://127.0.0.1:{args.porta}"
    print(f"\nInterface aberta em {endereco} (Ctrl+C para fechar)")
    if not args.sem_navegador:
        webbrowser.open(endereco)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nInterface fechada.")


if __name__ == "__main__":
    main()
