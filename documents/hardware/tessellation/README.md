# OpenOrbis: particionamento e domínios de tessellation

Os casos `point_size` de 1, 3 e 5 pixels exportam o tamanho pelo DS, habilitam
POS1/misc e rasterizam o domínio triangular como pontos. Compare os hashes e
contadores com PS4 para verificar o consumo do tamanho após tessellation.
Para cada tamanho, dois casos habilitam FrontFacing em v2 do PS no modo inteiro,
convertem o valor para float e o exportam no canal vermelho. Os hashes devem
coincidir com a referência vermelha constante nas duas orientações de face.
Os casos `viewport_layer=1` exportam os índices 1 de viewport e render target
pelo DS. O viewport 1 ocupa a metade direita de uma superfície 32×16 com duas
camadas, pitch 64 e stride de camada 4096 bytes. O probe exige escrita nessa
região da camada 1 e preservação da camada 0 e da metade esquerda. Esses novos
casos ainda requerem validação física; a checagem local foi apenas sintática.
O probe de isolines usa larguras de 1, 3 e 5 pixels. Para cada largura, compara
a cor constante com FrontFacing lido no PS nas duas orientações, exigindo hashes
e contadores iguais. Esses novos casos também aguardam execução no PS4.
Essa extensão foi preparada em fonte e ainda requer compilação com OpenOrbis
e execução no hardware; não estabelece por si só uma referência validada.

O probe também registra os particionamentos FracOdd e FracEven para os mesmos
domínios, topologias e fatores. Compare contadores e hashes `TESS_CASE` entre
PS4 e D3D12, sem exigir igualdade entre particionamentos diferentes. Esses casos
servem de referência para o caminho HLSL de hull/domain e ainda não foram
executados em hardware nesta atualização.

Fonte para um template OpenOrbis com GnmDriver e libkernel. Configura LS→HS→DS→PS, grava fatores explícitos e compara Integer com Pow2 nos oito pares de domínio/topologia aceitos pelo caminho nativo. Um contador atômico no DS e o hash da superfície RGBA8 registram a equivalência sem depender de uma contagem fixa de invocações do driver. Inclui fatores fracionários deliberadamente, para detectar arredondamento adicional introduzido pelo emulador.

A fonte foi preparada sem execução. A checagem de sintaxe usa declarações substitutas do SDK, não produz um binário OpenOrbis. Não estabelece semântica GCN para pares fora do contrato D3D. Na [especificação, seção 11.7.15](https://microsoft.github.io/DirectX-Specs/d3d/archive/D3D11_3_FunctionalSpec.htm), line é válido somente em isolines e triangle somente em tri/quad. No tessellator Microsoft/Mesa, `DumpAllPointsAsInOrderLineList` é uma visualização de depuração, não uma definição de conectividade guest; o gerador de isolines só distingue point de line.

O processamento de hardware de Pow2 segue Integer, preservando o pré-processamento feito pelo shader: [especificação Direct3D, 11.7.7.1](https://microsoft.github.io/DirectX-Specs/d3d/archive/D3D11_3_FunctionalSpec.htm#11.7.7.1%20Pow2%20Partitioning).
