# OpenOrbis: modos polygon por face

As variantes `extended_depth=1` usam escala Z 2 e offset -0,5, sem consumidor
de profundidade, e comparam o hash com o viewport normal. Elas verificam que
o intervalo Z não observado não altera cor, cobertura ou efeitos do GS.
Precisam de execução no PS4; não cobrem profundidade observada pelo PS ou OM.

Fonte para template OpenOrbis com GnmDriver/libkernel. Configura ES→GS→copy→PS,
com modos front/back point/fill, line/point e fill/line. O quarto caso desativa
as duas faces. Cada draw deve manter exatamente um incremento atômico no GS,
inclusive quando nenhuma face rasteriza. `FACE_CASE` registra hash da superfície
RGBA8 16×16, contador e resultado da submissão; `FACE_RESULT` compara os modos
de backing on-chip/off-chip. O caso com ambas as faces desativadas deve manter
a superfície zerada.

O fonte cobre seleção por face e efeitos anteriores à rasterização. Não cobre
bias, tessellation, ordem de efeitos do PS ou precisão completa de cobertura.

Os mesmos quatro casos também executam com escala X do viewport negativa
(`flip_x=1`), mantendo o offset em 8 e o viewport de 16 pixels. Compare os
hashes `FACE_CASE` entre PS4 e D3D12 para cada combinação de `kind`, `onchip`
e `flip_x`. O resultado agregado compara os backings, mas não comprova sozinho
que a inversão horizontal esteja correta. As variantes novas não foram
compiladas com OpenOrbis nem executadas em hardware nesta correção de build.
Nesta atualização foi conferida a sintaxe com headers stub; não foi compilado
um ELF OpenOrbis nem obtido resultado de execução desse fonte.

O checkpoint 47 acrescenta variantes reversed_depth=1, com escala Z -1 e offset 1, comparando hashes com o viewport normal sem consumidor de depth. Preserva efeitos do GS e exercita endpoints reversos dentro de [0,1]. A checagem local foi apenas de sintaxe com stubs; não comprova execução em PS4 nem o fallback de replay em Xbox.
