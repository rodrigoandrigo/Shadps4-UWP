# OpenOrbis: views de imagem com a mesma base

Fonte GnmDriver/libkernel: escreve RGBA8 UNORM e acessa o mesmo backing como R32_UINT, RGBA8_UINT e RGBA8_SINT, com wait entre operacoes. Cada caso compara texels e padding com a referencia, incluindo preservacao dos canais nao escritos. Detecta views incoerentes e escrita fora do destino. A extensao dos tres casos ainda requer compilacao OpenOrbis e execucao no hardware; nao cobre storage MSAA ou todas as combinacoes de formato/layout.

O lote F147/checkpoint 08 acrescenta probes de IMAGE_LOAD para R8/RG8 sRGB, RGB96 float e 5551, gravando os bits dos resultados em RGBA32_UINT. Confere canais ausentes, conversão e ordem dos campos com uma referência numérica. As fontes ainda precisam de link pelo OpenOrbis e execução em PS4; uma checagem de sintaxe no PC não comprova o comportamento do hardware.

O checkpoint 12 acrescenta probes BC1 sRGB, BC4 UNORM/SNORM e BC5 SNORM para palettes, canais ausentes e endpoints negativos. Continuam pendentes link OpenOrbis e execução em PS4.

O checkpoint 24 acrescenta RGB96 float em Thin1DThin, com um texel em ordem Morton 8x8 e comparação dos três canais e alpha. O probe continua aguardando build/link OpenOrbis e execução no PS4; a verificação de sintaxe com declarações locais no PC não substitui essas etapas.

O checkpoint 47 acrescenta leituras tiled de R8/RG8 sRGB e A2B10G10R10 SINT negativo. O resultado SINT é comparado como inteiro antes de imprimir os canais. Sintaxe conferida com declarações locais no PC; build/link OpenOrbis e execução em PS4 continuam pendentes.
