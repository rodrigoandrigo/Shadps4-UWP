# Diagnóstico por scripts do shadPS4-UWP

## Execução D3D12 sem janela

`scripts/Medir-GameplayD3D12.ps1 -Package <arquivo.pkg> -DurationSeconds 120`
usa a DLL e um swapchain de composição sem conexão com uma janela. Não instala
pacote nem lê teclado, mouse ou controles físicos. O processo recebe
`SHADPS4_UWP_ISOLATED_INPUT=1`; somente o controle virtual do primeiro jogador é
publicado. `-Schedule 'cross@15000:1000,options@30000:500'` programa botões em
milissegundos desde a criação do worker de entrada, antes do boot guest.
O script imprime o caminho de `input.txt` ao iniciar. Durante a execução,
esse arquivo aceita a mesma lista de eventos, com tempos absolutos desde o
início do worker. Para uma ação perto de `GAME_SAMPLE seconds=500`, por exemplo,
use `down@502000:1000,cross@505000:1000`. Substitua o arquivo por uma versão
completa em UTF-8 sem BOM; o worker atualiza a programação a cada 100 ms.
Programações inválidas preservam a anterior. Esse canal só é lido no modo
isolado e não injeta entrada no Windows.
O log `Isolated input schedule updated` registra a programação aceita e o
tempo do worker em milissegundos. Esse relógio começa antes do boot guest e
pode ter um deslocamento em relação a `GAME_SAMPLE seconds`; use o tempo do
worker para programar ações futuras. Pausas do depurador podem fazer um evento
curto expirar antes que o jogo leia o controle.
`TEXT_INPUT_PENDING` identifica pedidos de texto que aguardam o host.
`-TextInputValue 'TestPlayer'` permite respondê-los pela API do núcleo, sem
teclado ou janela. A opção não responde a campos de senha ou numéricos e não
confirma outros diálogos. Sem essa opção, o pedido permanece pendente.

`-UserDirectory` seleciona um perfil de teste gravável e permite reaproveitar
cache e saves entre execuções; omitir a opção cria um perfil novo em `Build`.
Não indique seu perfil original se desejar preservá-lo: copie-o primeiro.

`-UpdatePackage <atualizacao.pkg>` monta a atualização sobre o pacote base,
sem extração ou instalação. O núcleo exige o mesmo `TITLE_ID`, categoria
`gp` para a atualização e `gd` para o jogo base. Arquivos ausentes na atualização
continuam vindo do base; a enumeração reúne ambos. `UpdatePackageMounted` no
resumo confirma que a montagem foi aceita, sem comprovar compatibilidade do jogo.
Use um perfil separado para comparar versões e preservar os saves existentes.

`-Capture` solicita PNGs SDR do framebuffer nativo a cada 30 segundos quando
há flips. Eles ficam em `screenshots` no perfil de teste, acompanhados por JSON
com o trace de apresentação. O readback altera
o custo do frame capturado, portanto execute medições comparáveis sem essa
opção. HDR FP16 não é convertido por esse diagnóstico PNG.

`GAME_SAMPLE` registra tempo, flips acumulados e taxa no intervalo. Os dados
podem corresponder a logos, menus, carregamento ou gameplay. `PASS` confirma
somente término sem erro e algum flip; não confirma fase jogável, qualidade
visual ou 29–30 FPS. O resumo conserva esses campos como não verificados.
`samples.json` conserva as amostras; `summary.json` informa a maior taxa
observada e quantas amostras ficaram entre 29 e 30 FPS. Esses contadores não
identificam automaticamente uma fase jogável.
`DebuggerObserved` registra se o helper detectou um depurador em algum momento
do loop de apresentação. Essas sessões servem para diagnóstico; pausas e
single-step impedem comparar seus tempos como desempenho normal. O campo não
registra depuradores conectados apenas antes ou depois desse loop.
O prazo externo inclui 60 segundos para encerramento; em caso de bloqueio,
somente o processo filho desse teste é encerrado.
Uma exceção guest de acesso a endereço abaixo de 64 KiB gera
`guest-fault-<thread>.bin` no diretório da execução, contendo `EXCEPTION_RECORD`,
`CONTEXT` x64 e até 8 KiB da pilha. O handler apenas registra o contexto;
o núcleo continua responsável pelo tratamento e encerramento da sessão.
O arquivo companheiro `guest-memory-<thread>.bin` reúne páginas legíveis perto
dos ponteiros nos registradores, limitado a 64 KiB por registrador, e até 8 KiB
por ponteiro nos primeiros 128 slots da pilha. A coleta examina no máximo 512
páginas de 4 KiB, removendo repetições. Cada registro contém endereço e quantidade de bytes
(`uint64_t` little-endian), seguidos dos bytes lidos. As demais threads continuam
ativas; esse arquivo não é um snapshot atômico de toda a memória do jogo.

Execute na raiz do repositório com o núcleo UWP já compilado:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Testar-Shadps4Uwp.ps1 -Backend Both -Repetitions 2
```

O script compila um host nativo pequeno e carrega a DLL real do runtime. Não
compila novamente o emulador, não instala certificados ou pacotes e não usa GDK.
Precisa das ferramentas C++ do Visual Studio e do runtime UWP VCLibs x64 já
instalado. A ausência de uma dependência encerra a execução com erro.

## Isolamento de entradas

Cada execução usa um processo oculto, sem janela, loop de eventos, inicialização
do frontend, polling de teclado/mouse ou inicialização dos controles. Não usa
computer use, SendKeys, SendInput, cliques, hooks globais ou bloqueio dos
dispositivos do usuário. Os dados entram diretamente pelas funções exportadas
da DLL. O uso normal do teclado e mouse não é encaminhado ao diagnóstico.

Esse isolamento cobre entradas, não a disputa por CPU, GPU ou armazenamento com
outros programas. Os tempos registrados não são benchmark de desempenho.

## Cobertura

- Resolução dos exports e registro da versão da API.
- Ambiente Vulkan/Dozen e ambiente D3D12, cada um em processo separado.
- Arquivo temporário com padrão de 3 MiB + 37 bytes.
- Trinta combinações de leitura, incluindo leitura vazia, curta, múltiplos
  chunks, offsets desalinhados, EOF e leitura após EOF.
- Comparação byte a byte, posição final e sentinelas além do trecho lido.
- Prazo por processo, código de saída e repetição em diretórios independentes.

As verificações de gráficos confirmam apenas a inicialização do ambiente. Não
renderizam uma cena nem comprovam correção visual. As leituras usam buffers host;
não comprovam aliases guest, swap de 8 GiB ou o limite de memória no Xbox.
O diagnóstico não inicia jogos e não valida a interface XAML, gameplay ou o
pacote instalado no console. Para comportamento guest, há homebrews em
`scripts/openorbis`, incluindo `ram-alias-windows`.

## Opções e resultados

`-Backend` aceita `Both`, `Dozen`, `D3D12` ou `Storage`. `Storage` executa apenas
as leituras, sem checagem de ambiente gráfico. `-Configuration` aceita `Release`
ou `Debug`; `-RuntimeDirectory` permite indicar outro runtime já compilado.
`-Repetitions` controla a quantidade de processos por backend e
`-TimeoutSeconds` limita cada processo, com padrão de 120 segundos.

Os resultados ficam em `Build/ScriptDiagnostics/<id>/`, ou no destino indicado
por `-OutputDirectory`. Há `compile.log`, `summary.json` e stdout/stderr por
execução. O resumo registra o hash SHA-256 da DLL e os limites da cobertura.
Qualquer falha ou timeout produz erro no script; resultados parciais são
preservados. O encerramento por timeout atinge somente o processo iniciado pelo
script. Os arquivos gerados são mantidos para investigação.

## Conjunto de recursos D3D12

Execute na raiz, usando PowerShell 7 e um build Release configurado:

```powershell
pwsh -NoProfile -File scripts/Testar-ParidadeD3D12.ps1
```

O script recompila o núcleo e liga o diagnóstico aos objetos reais de ImageCache
e ShaderCache. Quinze cenários combinam nove famílias sem compressão e BC1/BC2/BC3,
incluindo views linear e sRGB nos dois sentidos. Verificam reutilização do recurso entre
views, upload, escrita UAV, barriers, leitura SRV por shader, fence e readback.
Verificam bytes, decodificação BC, alfa e interpretação float, SNORM e sRGB. A execução usa processo
oculto, não recebe teclado/mouse e não instala pacotes. Resultados e logs ficam
em `Build/D3D12Parity/<id>/`, incluindo `summary.json`.

A integração F147/checkpoint 08 amplia a mesma execução com oito casos de
R8/RG8 sRGB, RGB96 float/uint/sint, 5551 e 10:10:10:2 assinado; dez casos
combinam D16S8/D24S8/D32S8, duas camadas, clears independentes, 1/4 amostras e
readback (D24S8 somente com uma amostra). Seis draws verificam saída SNORM
compactada com máscaras 1/5/15 e 1/4 amostras, preservando os canais não escritos.
São 83 cenários no mesmo processo. O SNORM amostrado não passa por readback
lossy; a escrita usa seu carrier UINT e grupo próprio de draw/readback.
A aprovação exige os marcadores de todos esses grupos. As dependências PE e de
link do núcleo são verificadas contra Mesa. Quando a camada de debug D3D12
está disponível, qualquer ERROR/CORRUPTION também reprova a execução.

O conjunto passou localmente no PC. Não comprova todos os formatos, equivalência
com Vulkan, comportamento no Xbox ou gameplay.

O mesmo processo valida a ligação VS/HS/DS/PS: campos float32 e uint32 por
control point e int32 por patch atravessam SPIR-V → HLSL → DXIL e um draw offscreen.
O readback deve conter verde quando os padrões inteiros chegam intactos ao DS.
O mesmo draw verifica arrays de inteiros por control point, arrays bidimensionais
por patch e arrays de matrizes não quadradas. A validação negativa inclui arrays
com igual número de elementos e dimensões diferentes.
Arrays escalares float/int/uint ampliam a assinatura e verificam o transporte
denso, incluindo comparação dos bits de zero negativo e de um NaN com payload
conhecido. Não há conversão numérica entre os tipos usados no payload do patch.
Assinaturas incompatíveis e HS com barreira devem ser rejeitados explicitamente.
O VS produz Position, PointSize, ClipDistance e CullDistance. O HS modifica os
valores e o DS verifica sua chegada. Outros dois draws usam clip ou cull
distance negativa e devem preservar o fundo vermelho. O DS usa tamanhos
independentes de distância para entrada e saída; uma interface HS/DS
incompatível também deve ser rejeitada. PointSize é verificado como dado entre
estágios, sem medir tamanho de pontos rasterizados.
Um draw adicional verifica expansão de pontos de 1, 3 e 5 pixels: compara todos
os pixels da superfície de 32×16 com a referência, incluindo um ponto com W=2,
centro fora do volume, clipping de profundidade e clip/cull distances negativas.
Esse draw chama o helper de produção usado pelo runtime; não executa um jogo
nem comprova todo o CommandRuntime.
Outro draw executa VS → GS → stream-out → buffer → VS de reexecução → expansão
de pontos → PS. Usa GpuCommands da produção para zerar o contador, construir os
argumentos e executar o draw indireto. Confere oito registros capturados, todos
os pixels e a correspondência entre PrimitiveID e cor dos pontos visíveis.
PointSize e clip/cull distances atravessam a entrada e saída do GS. Os shaders
guest desse conjunto passam por SPIR-V → HLSL → DXIL.
Dois draws adicionais comparam pontos gerados pelo DS diretamente com a captura
e reexecução indireta. Dois patches sobrepostos têm PrimitiveID codificado na
cor: a superfície deve coincidir byte a byte e conter o identificador do segundo
patch. O contador deve ser não nulo, alinhado ao registro e caber no buffer.
Na validação local foram capturados 24 pontos. Os fragment shaders desses casos
também vêm de SPIR-V e não declaram os exports de PointSize/clip/cull não usados;
a ligação de produção preserva a posição de PrimitiveID na assinatura.
Os onze casos de rasterização são executados nas duas orientações de face e
com 1/4 amostras, totalizando 44 cenários. Os fragment shaders SPIR-V verificam
FrontFacing nos pontos. O stencil aceita apenas a face frontal, rejeitando a
traseira, e os estados de entrada incluem culling e wireframe: a normalização
de produção deve manter os pontos preenchidos e front-facing. MSAA4 usa resolve
antes do readback; os pontos com limites inteiros seguem a referência por pixel,
e os pontos do DS são comparados entre o caminho direto e o capturado.
Dois casos selecionam o segundo viewport (16×16, deslocado para a direita) e a
segunda camada de uma superfície array. Conferem a imagem completa e que a
camada zero permanece vazia, com expansão de pontos e com GS de passagem. O
resolve e o readback percorrem as duas camadas. A assinatura DXIL do VS de
reexecução também é verificada: viewport e camada devem ser transportados como
dados comuns, sem os exports de sistema restritos a certos estágios/dispositivos.
Os casos de linha usam dois segmentos horizontais em sentidos opostos, um com
W=2, largura de 3 pixels e versões contínua/tracejada (máscara 0x5555, passo de
1 pixel). VS/GS/PS vêm de SPIR-V. Os quatro vértices atravessam captura e draw
indireto no viewport/camada 1. A referência por pixel verifica largura, sentido
do tracejado, cor/PrimitiveID, FrontFacing e seleção frontal do stencil.
Os módulos são gerados das fontes `tessellation-types.vert/.tesc/.tese` e
`point-size.vert`, `point-pass.geom` e `point-identity.frag` pelo
`glslangValidator.exe` do build; esse executável precisa estar compilado.

Validação local: `Both`, duas repetições, passou nos quatro processos, totalizando
120 combinações de leitura. Nenhum pacote foi instalado. Isso é evidência no PC,
não execução no Xbox.

## Extensão checkpoint 12

A execução atual reúne 108 cenários. Depth/stencil passa a incluir D24S8 MSAA4
e preservação do byte superior do backing guest. Nove dispatches GCN validam
aliases raw BC1/BC3/BC4/BC5, interpolação e alfa sRGB, incluindo leitura fora
do primeiro bloco. Usam endereços guest próprios dentro do intervalo de 40 bits.

Nove casos de CommandRuntime verificam captura GPU de RGBA8 sRGB, RGB10A2 e
RGBA16 float com padding de linha, abertura do handle compartilhado, readback
e recusa de fontes incompatíveis/sujas. Cinco consultas de ImageCache verificam
mip, camada e rejeição de ranges parciais ou sujos. Erros e corrupção nas filas
de debug dos dispositivos de diagnóstico reprovam o conjunto.

Esses casos ampliam os 83 cenários da integração F147/checkpoint 08. Não forçam
a ausência de D32S8 no dispositivo, não validam todo PM4 e não medem gameplay
ou desempenho no Xbox.
