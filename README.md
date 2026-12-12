


![header](https://capsule-render.vercel.app/api?type=rounded&color=gradient&text=%20MVP+acadêmico:+CardioCare-AI+com+Machine+Learning%20&&width=680&height=200&fontSize=30&textBg=true)


# MVP acadêmico: classificação de doença cardíaca com Machine Learning - ML 
## Pós-Graduação em Engenharia de Software — PUC-Rio Disciplina: Engenharia de Sistemas de Software Inteligentes
### Aluna: Elaine das Chagas Bundscherer 
##### [English version](docs/README.en.md)

## Índice 
[Introdução](#Introdução)

[Projeto](#Projeto)

[Arquitetura-MVP](#Arquitetura-mvp)

[Estrutura do projeto](#Estrutura)

[ML - O que é aprendizado de máquina?](#ML)

[Como o experimento foi realizado](#Experimento)

[Os arquivos do projeto-mvp - conforme os requisitos](#Arquivos)

[Execução - Executar localmente sem Docker e com o Docker](#Execução)

[Fluxo da aplicação e da API](#Fluxo)

[Front-End](#Front-End)

------

## Introdução

Protótipo acadêmico para estudo, testes e experimentação com notebook de machine learning, API Flask e interface HTML/CSS/JavaScript separada. **Não é validado clinicamente e não deve ser usado para diagnóstico, decisões de saúde ou triagem real.** A classe predita não é uma estimativa de risco futuro.

O conjunto de dados utilizado é limitado e não permite assegurar que os resultados se apliquem a outras populações ou regiões. Investigar diferenças demográficas e geográficas exigiria dados adequados e avaliações adicionais fora do escopo do MVP. Essas características não devem ser presumidas ou inventadas.

"_O ML é um subconjunto da ciência da computação, ciência de dados e inteligência artificial (IA) que permite que os sistemas aprendam e melhorem com os dados sem intervenções adicionais de programação_." [Cinco tipos de aprendizado de máquina para conhecer](https://www.ibm.com/br-pt/think/topics/machine-learning-types#1694164798)

[Índice](#Índice)

## Projeto 

### Este quadro segue o [modelo oficial de Louis Dorard](docs/Machine-Learning-Canvas.md) apresentado nos slides da Aula 1 - Engenharia de Sistemas de Software Inteligentes - da PUC-Rio, adaptado para o sistema:

### Bloco do ML Canvas	Especificação do Projeto (CardioCare AI — Predição Cardíaca)
1. **Proposta de Valor**: Proposta de Fornecer um Protótipo como ferramenta web rápida, acessível e que poderia servir como ferramenta preventiva de apoio à triagem clínica para identificar pacientes com alto risco de doença cardíaca, auxiliando no encaminhamento médico precoce.(O Protótipo Não é validado clinicamente e não deve ser usado para diagnóstico, decisões de saúde ou triagem real)
2. **Fonte de Dados**: Base pública validada Heart Failure Prediction Dataset (UCI / Kaggle), contendo 918 registros históricos de pacientes e 11 indicadores clínicos reais, hospedada via URL pública no GitHub.
3. **Tarefa de ML	Aprendizado Supervisionado, Classificação Binária**:
 
            • Entrada (X): 11 atributos clínicos do paciente.
            • Saída (Y): Classe 0 (Baixo Risco / Normal) ou Classe 1 (Alto Risco / Alerta).
   
4. **Atributos (Features)**: Age (Idade), Sex (Sexo), ChestPainType (Dor no Peito), RestingBP (Pressão Arterial em Repouso), Cholesterol (Colesterol), FastingBS (Glicemia em Jejum), RestingECG (ECG), MaxHR (Freq. Cardíaca Máx.), ExerciseAngina (Angina), Oldpeak (depressão segmento ST,valor numérico, deslocamento para baixo do segmento ST no ECG) e ST_Slope (inclinação do segmento ST).
5. **Criação de Modelos**: Treinamento off-line no Google Colab (Scikit-Learn) comparando KNN, Árvore de Decisão (CART), Naive Bayes, SVM e Random Forest com StandardScaler, MinMaxScaler e otimização via GridSearchCV.
6. **Avaliação Off-line**: Validação cruzada off-line no Google Colab estratificada (10-fold StratifiedKFold) nos 80% de treino e teste final nos 20% reservados (Holdout). Critério de aprovação automatizado via Pytest exigindo acurácia ≥ 80%.
7. **Execução das Predições**: Modelo campeão serializado (.pkl) embarcado em uma API REST (Flask) rodando em porta isolada, consumida sob demanda pelo formulário do Front-end (HTML/CSS/JS Vanilla).
8. **Decisões e ação**: O usuário recebe na tela a classificação experimental produzida pelo modelo.
9. **Testes e monitoramento**: O arquivo `api/test_app.py` contém testes automatizados para a API e para o modelo. Quando executados manualmente
com Pytest, eles verificam, entre outros aspectos, se a acurácia e o recall atingem os limites definidos. Não há monitoramento contínuo implementado neste MVP.
10. **Diagrama Visual do Fluxo do Canvas (Mermaid)**:


```mermaid
flowchart LR
    subgraph Negocio ["🎯 Visão de Negócio & Valor"]
        direction TB
        V["<b>Proposta de Valor:</b><br/>Triagem preventiva rápida de risco cardíaco"]
        D["<b>Decisão:</b><br/>Classificar paciente em Baixo Risco (0) ou Alerta (1)"]
    end

    subgraph Dados ["🗄️ Dados & Engenharia"]
        direction TB
        F["<b>Fonte:</b> Heart Failure Dataset (918 registros)"]
        A["<b>11 Features Clínicas:</b><br/>Idade, Pressão (RestingBP), Colesterol, ECG, etc."]
    end

    subgraph IA ["🧠 Modelagem & Qualidade (MLOps)"]
        direction TB
        M["<b>Treinamento (Colab):</b><br/>KNN, CART, NB, SVM, RF + GridSearchCV"]
        Q["<b>Validação (Pytest):</b><br/>Holdout 80/20 + Assert Acurácia >= 80%"]
    end

    subgraph Prod ["🚀 Operação Full Stack"]
        direction TB
        P["<b>Execução em Tempo Real:</b><br/>Front-end (JS) ⇄ API Flask + Modelo (.pkl)"]
    end

    Negocio --> Dados --> IA --> Prod
```

[Índice](#Índice)

## Arquitetura-mvp

<img width="546" height="565" alt="grafik" src="https://github.com/user-attachments/assets/69756814-38fc-4eca-9fe5-bdd2702a6ffb" />


O notebook atualizado está no diretório [api/MachineLearning/notebooks/Predicao_Doenca_Cardiaca_A.ipynb](api/MachineLearning/notebooks/Predicao_Doenca_Cardiaca_A.ipynb). Esse é o link do Colab -> [Google Colab](https://colab.research.google.com/drive/1mDXO10ZhG3y53Pxy_IkTbA_vl3N_huph) O modelo foi serializado com scikit-learn 1.6.1, outras versões não são garantidamente compatíveis.

<img width="1010" height="454" alt="grafik" src="https://github.com/user-attachments/assets/2099b8c1-2206-4e8e-bd15-072e06aa70ec" />

[Índice](#Índice)


## Estrutura
## Estrutura do projeto - front-end e a API

O projeto adota uma **arquitetura cliente-servidor desacoplada** organizada em **monorepo**[<sup>1</sup>](docs/acs-d-m.md). A aplicação possui um front-end estático (HTML/CSS/JS) que se comunica via HTTP/JSON com uma API REST em Python/Flask. A API incorpora diretamente o pipeline de Machine Learning (.pkl), previamente treinado em ambiente offline (notebook), para realizar inferências em tempo real no endpoint POST /predict.

O sistema pode ser executado diretamente em ambiente local por meio de um ambiente virtual Python (venv), sem dependências externas de infraestrutura. De forma opcional, o projeto também disponibiliza suporte à conteinerização independente com Docker e Docker Compose, utilizando Nginx para servir o front-end e um contêiner dedicado para a API.

O front-end e a API estão em diretórios separados. Os arquivos de treinamento e teste ficam dentro da API, mas o treinamento é realizado no notebook, independentemente da aplicação.

```text
mvp-predicao-cardiaca/
├── README.md                            # Apresentação e instruções do projeto
├── .gitignore                           # Arquivos locais ignorados pelo Git
├── compose.yaml                         # Serviços opcionais de API e front-end no Docker
├── heart.csv                            # Cópia do dataset público usado no notebook
├── arquitetura-mvp.jpg                  # Imagem de arquitetura do projeto
├── api/                                 # Back-end e arquivos do experimento de ML
│   ├── app.py                           # Configuração Flask e rota POST /predict
│   ├── validacao.py                     # Validação, ordem e mapeamento dos campos
│   ├── predicao.py                      # Carga do pipeline e chamada de predict
│   ├── requirements.txt                 # Dependências Python da API e dos testes
│   ├── test_app.py                      # Testes de validação, API e modelo
│   ├── Dockerfile                       # Imagem Docker da API
│   ├── .dockerignore                    # Arquivos excluídos da imagem da API
│   ├── README                           # Arquivo existente no diretório da API
│   └── MachineLearning/
│       ├── notebooks/
│       │   ├── Predicao_Doenca_Cardiaca_A.ipynb  # Experimento documentado para Colab
│       │   └── predicao_doenca_cardiaca_a.py    # Exportação em Python do notebook
│       ├── data/
│       │   ├── X_test_cardiaco.csv      # Entradas codificadas da partição de teste
│       │   └── y_test_cardiaco.csv      # Classes esperadas da partição de teste
│       └── pipelines/
│           └── modelo_cardiaco_pipeline.pkl  # StandardScaler e KNN treinados
├── front/                               # Interface web
│   ├── index.html                       # Formulário e conteúdo da página
│   ├── styles.css                       # Estilos visuais
│   ├── scripts.js                       # Exemplo fictício e comunicação com a API
│   ├── img/consulta-cardiovascular.png  # Imagem de fundo gerada por IA
│   ├── Dockerfile                       # Imagem Docker do front-end com Nginx
│   └── .dockerignore                    # Arquivos excluídos da imagem do front-end
└── docs/
    ├── guia-estudo-apresentacao.md      # Explicação do notebook e da aplicação
    ├── resultados-testes.md             # Registro dos testes e da refatoração
    └── Machine-Learning-Canvas.md       # Resumo sobre o método visual criado por Louis Dorard
    └── README.en.md                     # README traduzido em inglês mais resumido que o original
    └── acs-d-m.md.                      # Nota de rodapé para arquitetura cliente-servidor desacoplada 
```

Essa árvore descreve os arquivos presentes na cópia local. Os ambientes virtuais, caches e o histórico interno do Git não aparecem nela.

[Índice](#Índice)

## ML
### O que é aprendizado de máquina?

Em vez de seguir regras programadas para cada situação, o aprendizado de máquina (ML) usa algoritmos para identificar padrões em dados e, com base neles, fazer previsões ou recomendações. À medida que recebe novos dados, o modelo pode ser atualizado ou treinado novamente para melhorar suas estimativas — embora isso não aconteça automaticamente em todos os sistemas.

Por exemplo, lojas virtuais podem analisar compras anteriores e outros sinais de interesse para recomendar produtos. Essas recomendações ajudam a personalizar a experiência, mas também podem influenciar o que o consumidor escolhe comprar. A qualidade das previsões depende dos dados e do modelo, dados incompletos ou enviesados podem levar a resultados inadequados.

**Aprendizado de máquina** (*machine learning*, ou ML) é  também uma área da computação em que algoritmos aprendem padrões a partir de dados, em vez de depender apenas de regras escritas manualmente. Neste projeto usamos **aprendizado supervisionado**: durante o treinamento, o algoritmo recebe exemplos com atributos de entrada (`X`) e uma classe conhecida (`y`).

A tarefa é de **classificação**: a partir de 11 variáveis registradas na base, o modelo retorna uma das classes da coluna `HeartDisease`: `0`(Normal) ou `1` (Doença Cardíaca). A classe é uma saída do experimento, não um diagnóstico médico nem uma previsão comprovada de risco futuro.


## Experimento
### Como o experimento foi realizado

O notebook, inspirado nos materiais da disciplina _(Implementação de Modelos de Machine Learning - Professora Tatiana Escovedo)_, documenta cada etapa:

1. **Carga e análise dos dados:** lê [heart.csv](heart.csv) por uma URL pública e examina suas colunas, estatísticas e distribuição das classes. A cópia possui 918 registros e 12 colunas: 11 atributos e uma classe alvo.
2. **Preparação:** converte categorias textuais para números e separa os dados em 80% para treino e 20% para teste, preservando aproximadamente a proporção das classes (*holdout* estratificado).
3. **Comparação:** avalia KNN, árvore de classificação, Naive Bayes, SVM e Random Forest com dados sem escalonamento, padronizados e normalizados. A validação cruzada estratificada divide os dados de treino em dez partes para comparar os candidatos.
4. **Otimização:** usa `GridSearchCV` para experimentar hiperparâmetros de KNN, SVM e Random Forest e seleciona, entre esses três candidatos otimizados, aquele com melhor acurácia média de validação cruzada.
5. **Avaliação e exportação:** avalia o modelo selecionado na partição de teste reservada e salva o pipeline e os arquivos `X_test` e `y_test`. Os testes de desempenho usam esses arquivos, eles não são necessários para responder a uma requisição da aplicação.

O pipeline escolhido nos arquivos atuais contém um **`StandardScaler` e um KNN** com sete vizinhos e distância Manhattan. O KNN compara um novo conjunto de atributos aos exemplos de treino próximos para produzir uma classe. A padronização ajustada faz parte do pipeline salvo, os **mapeamentos das categorias são feitos fora dele** e devem permanecer consistentes entre notebook e API.

No resultado atual, o modelo obteve aproximadamente **88,04% de acurácia** e **91,18% de recall para a classe positiva** na partição de teste. Dos 102 casos positivos dessa amostra, 93 foram identificados e 9 não foram. Esses números descrevem apenas este experimento: não demonstram validade clínica, ausência de overfitting ou desempenho equivalente em outras populações. O conjunto contém valores zero em colesterol e pressão que merecem investigação, não se presume aqui como eles surgiram.

<img width="1317" height="850" alt="Execução local do programa no terminal com gráficos gerados" src="https://github.com/user-attachments/assets/829a2571-62e2-4afa-b063-2b2c762efccb" />
<em>Essa imagem mostra eu testando o programa no terminal fora do Colab, o colab usa display **para gerar visualizações ricas**. Ele é uma função do ambiente, ao invés de print .</em>


[Índice](#Índice)

## Arquivos

### Os arquivos do projeto-mvp - conforme os requisitos - Para estudar cada etapa com mais detalhes:
- O Arquivo para a carga e análise dos dados salvo aqui no Github: [heart.csv](heart.csv),
  a origem [Kaggle](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction).
- Este documento aqui no GitHub [README](README.md).
- Consulte o [guia de estudo e apresentação](docs/guia-estudo-apresentacao.md), para mais detalhes.
- O notebook colab pode ser aberto ou baixado no [Google Colab](https://colab.research.google.com/drive/1mDXO10ZhG3y53Pxy_IkTbA_vl3N_huph), o acesso depende das
  permissões de compartilhamento configuradas no Google Drive, durante o mvp está público. Existe um exemplar salvo aqui no GitHub, atualizado está em
  [api/MachineLearning/notebooks/Predicao_Doenca_Cardiaca_A.ipynb](api/MachineLearning/notebooks/Predicao_Doenca_Cardiaca_A.ipynb)
- [O modelo_cardiaco_pipeline.pkl — o pipeline campeão completo (scaler + classificador), serializado com pickle.](api/MachineLearning/pipelines).
- [X_test_cardiaco.csv](api/MachineLearning/data/X_test_cardiaco.csv) e [y_test_cardiaco.csv](api/MachineLearning/data/y_test_cardiaco.csv) — o golden dataset (20% de teste), usado pelos testes automatizados com PyTest para garantir que o modelo implantado atenda aos requisitos mínimos de desempenho.
- Vídeo do MVP em: [Vídeo-Apresentação](https://youtu.be/gCa04O2Zgl0).

## Execução

## 1. Executar localmente sem Docker

É necessário Python 3.11 a 3.13. Clone o repositório, entre na pasta do projeto e crie um ambiente virtual. No exemplo abaixo usamos Python 3.13 no macOS ou Linux, se usar outra versão compatível, substitua `python3.13, vá para o diretório onde gostaria de clonar o diretório (ou baixe o arquivo zip, assim não sera necessário clonar e essa linha do git clone é desnecessária, mas vale lembrar que "cd mvp-predicao-cardiaca" depende de onde o terminal foi aberto — e que a pasta extraída do ZIP pode ter outro nomepor exemplo "mvp-predicao-cardiaca-main"):

```bash
git clone https://github.com/Elainecbr/mvp-predicao-cardiaca.git
cd mvp-predicao-cardiaca
python3.13 -m venv .venv-api
source .venv-api/bin/activate
python -m pip install -r api/requirements.txt
python api/app.py
```

<img width="797" height="58" alt="image" src="https://github.com/user-attachments/assets/5fb00718-4ce4-4358-886b-278b66dcc59f" />

<img width="815" height="105" alt="image" src="https://github.com/user-attachments/assets/d102be61-e485-4c8f-b2e9-47368ad3cc3e" />


## Em outro terminal (uma nova janela do terminal), na mesma pasta "mvp-predicao-cardiaca" ou faça
cd mvp-predicao-cardiaca para estar nesta pagina:


```bash
python3 -m http.server 8000 --directory front --bind 127.0.0.1
```
<img width="804" height="58" alt="image" src="https://github.com/user-attachments/assets/e8d7ae70-7de2-44f0-b56b-4d2a4d8fc12b" />


Abra <http://127.0.0.1:8000>. A API funciona em `http://127.0.0.1:5000`. Os serviços são para uso local e não possuem autenticação nem configuração de produção. Para parar cada servidor, pressione `Ctrl+C` no terminal correspondente.

Para executar os testes, com o ambiente virtual ativado:

```bash
python -m pytest api/test_app.py -q
```
### Sobre os testes automatizados

Os testes deste projeto são automatizados pelo Pytest, mas **não são executados automaticamente ao iniciar a API, usar o formulário ou iniciar os contêineres**. Eles precisam ser executados separadamente, com o ambiente virtual ativado, a partir da pasta raiz do projeto:

O Pytest encontra e executa os testes definidos em api/test_app.py. Eles verificam, entre outros pontos, a validação e a conversão dos dados, as respostas da API e o desempenho do modelo na partição de teste salva. Não é necessário iniciar os servidores para executá-los: os testes usam um cliente de teste do Flask.

A execução separada permite verificar o projeto quando desejado, mas não representa monitoramento contínuo nem bloqueia automaticamente a implantação. Os resultados são verificações técnicas do protótipo e não comprovam validade clínica.

----

#### Para desativar o ambiente virtual
Basta digitar deactivate diretamente no terminal. 
Ao ativar o ambiente com source .venv-api/bin/activate, o script já carregou a função deactivate na memória do seu terminal atual. Então use deactivate, para desativar.

----
## Executar com Docker (opcional)

Instale e inicie o Docker Desktop com o plugin Docker Compose. Na raiz do projeto:

```bash
docker compose up --build
```

O Compose cria dois contêineres independentes: a API Flask na porta 5000 e o front-end servido pelo Nginx na porta 8080. Abra <http://127.0.0.1:8080>,  ambos os serviços ficam disponíveis somente no próprio computador. Pressione `Ctrl+C` para parar e, para remover os contêineres criados pelo Compose:

```bash
docker compose down
```

A porta 5000 é usada pela API nas duas opções,  a porta 8000 serve o front-end local e a 8080 serve o front-end no Docker. As portas correspondentes precisam estar livres. Não execute simultaneamente as duas APIs na porta 5000. O servidor Flask usado aqui é destinado à demonstração local, não à produção.

[Índice](#Índice)

## Fluxo
## Fluxo da aplicação e da API

O modelo já é carregado na inicialização da API. Uma requisição de predição **não treina novamente** o modelo:

```mermaid
flowchart TD
    A["Formulário: 11 campos ou exemplo fictício"] --> B["JavaScript envia JSON para POST /predict"]
    B --> C{"JSON e campos válidos?"}
    C -- "Não" --> D["API retorna erro HTTP"]
    C -- "Sim" --> E["validacao.py: categorias e ordem das entradas"]
    E --> F["predicao.py: chama pipeline carregado"]
    F --> G["StandardScaler → KNN"]
    G --> H["API retorna classe 0 ou 1 em JSON"]
    H --> I["Front-end apresenta resultado experimental"]
    F -. "Erro na predição" .-> J["API registra o erro e retorna HTTP 500"]
```

1. A interface coleta as 11 variáveis do conjunto de dados, sem nome, telefone ou data de nascimento, e envia um JSON para `POST /predict`.
2. A API valida os campos, converte as categorias usando os mesmos mapeamentos do notebook e os coloca na ordem usada no treinamento.
3. O pipeline salvo aplica a padronização e o classificador e retorna `{"prediction": 0}` ou `{"prediction": 1}`.

A rota e a configuração Flask ficam em [api/app.py](api/app.py),  a validação e os mapeamentos em [api/validacao.py](api/validacao.py),  e a carga e execução do modelo em [api/predicao.py](api/predicao.py). Os testes e seus resultados estão explicados em [docs/resultados-testes.md](docs/resultados-testes.md).

```mermaid
flowchart LR
    subgraph Client ["🖥️ Front-end (Porta 8080)"]
        A["Formulário Web<br/>(HTML / CSS / JS Vanilla)"]
    end

    subgraph Server ["⚙️ Back-end API (Flask - Porta 5000)"]
        B["Rota POST /predict<br/>(Validação Schema)"]
        C["Pré-processamento<br/>& Pipeline (.pkl)"]
        D["Modelo Treinado<br/>(Scikit-Learn)"]
    end

    subgraph QA ["🛡️ Qualidade (testes)"]
        E["Testes<br/>(Pytest + Assert Acurácia)"]
    end

    A -- "1. Envia dados (JSON)" --> B
    B -- "2. Encaminha dados validados" --> C
    C -- "3. Aplica escala e prediz" --> D
    D -- "4. Retorna Classe (0 ou 1)" --> B
    B -- "5. Exibe resultado na tela" --> A
    E -. "Valida API e Modelo" .-> Server
```
A opção **Preencher exemplo fictício** preenche os 11 campos para demonstrar a aplicação sem usar dados pessoais,  ela não modifica o dataset nem treina o modelo. Os limites exibidos junto aos campos são validações técnicas do protótipo, não valores clínicos de referência.

[Índice](#Índice)

## Front-End

<img width="518" height="806" alt="grafik" src="https://github.com/user-attachments/assets/cd78c40e-99d9-4265-8343-b7e008476345" />

A aplicação não grava as entradas. Isso não garante conformidade com a LGPD: dados clínicos são sensíveis e seu tratamento real exige avaliação adequada de segurança, privacidade e base legal. Não utilize dados reais neste protótipo. Não solicitar nome ou contato e não gravar as entradas na aplicação — reduz bastante a quantidade de informação tratada e é uma boa prática. A diferença é que isso, sozinho, não demonstra que os dados são anônimos em todas as situações nem que todas as obrigações legais foram atendidas.

Os testes de desempenho usam a partição de teste salva no projeto,  os limiares de 0,80 são verificações técnicas iniciais, não critérios de validade clínica. O pickle deve ser carregado apenas de fonte confiável: arquivos pickle podem executar código ao serem abertos.

Fonte do conjunto de dados: [Heart Failure Prediction Dataset, fedesoriano (Kaggle)](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction)., [heart.csv](heart.csv) é a cópia utilizada pelo projeto. A interface é uma primeira implementação inspirada no meu mockup,  a imagem de fundo foi gerada por IA.

----
## Feramentas do GitHub, para visualizar o projeto

**O GitDiagram** é uma ferramenta gratuita e de código aberto que usa IA para transformar qualquer repositório do GitHub, quando já se tem um projeto pronto no GitHub, em um diagrama interativo de arquitetura. O site ajuda a visualizar, documentar e compartilhar a estrutura do sistema em segundos, na página da ferramenta o diagrama é clicável, interativo e possibilita navegar pelo projeto. O Vídeo resumo com IA. A ferramenta permite também criar um vídeo curto de cerca de um minuto com narração e legendas explicando o que o  projeto faz e como as peças principais se conectam. Abaixo o GitDiagram exportado como Mermaid, e os links da ferramenta GitDiagram.

```mermaid
graph TD
%% Generated by https://gitdiagram.com/Elainecbr/mvp-predicao-cardiaca

 A[Visitar o GitDiagram] --> B[Ir para o vídeo gerado]
    
    %% Sintaxe: click ID_DO_NO "URL" "Texto ao passar o mouse"
    click A "https://gitdiagram.com/elainecbr/mvp-predicao-cardiaca" "Abrir GitDiagram"
    click B "https://gitdiagram.com/elainecbr/mvp-predicao-cardiaca/video" "Ir para o vídeo do  GitDiagram" _blank
```


```mermaid

%% Generated by https://gitdiagram.com/Elainecbr/mvp-predicao-cardiaca

flowchart TD

subgraph group_frontend_ui["Frontend Form UI"]
  node_front_form["Clinical Data Form<br/>[index.html]"]
  node_front_script["Form Submission Script<br/>[scripts.js]"]
end

subgraph group_flask_api["Flask Prediction API"]
  node_flask_app["Flask Predict Endpoint<br/>[app.py]"]
  node_validation["Feature Validation Encoding<br/>[validacao.py]"]
  node_prediction_loader["Pipeline Loading Prediction<br/>[predicao.py]"]
end

subgraph group_ml_offline["Offline ML Training"]
  node_model_pipeline["Serialized ML Pipeline"]
  node_training_notebook["Model Training Notebook"]
  node_heart_dataset[("Heart Failure Dataset<br/>[heart.csv]")]
  node_golden_dataset[("Golden Test Dataset")]
end

node_user(("User Submitting Form"))

node_user -->|"submits clinical form"| node_front_form
node_front_script -->|"POST /predict JSON"| node_flask_app
node_front_script -->|"shows classification result"| node_user
node_flask_app -->|"calls encode_features"| node_validation
node_flask_app -->|"loads and runs model"| node_prediction_loader
node_prediction_loader -->|"imports FEATURES"| node_validation
node_prediction_loader -->|"loads pipeline predict"| node_model_pipeline
node_training_notebook -->|"trains on dataset"| node_heart_dataset
node_training_notebook -->|"exports champion pipeline"| node_model_pipeline
node_training_notebook -->|"exports test data"| node_golden_dataset

click node_front_form "https://github.com/elainecbr/mvp-predicao-cardiaca/blob/main/front/index.html"
click node_front_script "https://github.com/elainecbr/mvp-predicao-cardiaca/blob/main/front/scripts.js"
click node_flask_app "https://github.com/elainecbr/mvp-predicao-cardiaca/blob/main/api/app.py"
click node_validation "https://github.com/elainecbr/mvp-predicao-cardiaca/blob/main/api/validacao.py"
click node_prediction_loader "https://github.com/elainecbr/mvp-predicao-cardiaca/blob/main/api/predicao.py"
click node_model_pipeline "https://github.com/elainecbr/mvp-predicao-cardiaca/blob/main/api/MachineLearning/pipelines/modelo_cardiaco_pipeline.pkl"
click node_training_notebook "https://github.com/elainecbr/mvp-predicao-cardiaca/blob/main/api/MachineLearning/notebooks/predicao_doenca_cardiaca_a.py"
click node_heart_dataset "https://github.com/elainecbr/mvp-predicao-cardiaca/blob/main/heart.csv"
click node_golden_dataset "https://github.com/elainecbr/mvp-predicao-cardiaca/blob/main/api/MachineLearning/data/X_test_cardiaco.csv"

classDef toneNeutral fill:#f8fafc,stroke:#334155,stroke-width:1.5px,color:#0f172a
classDef toneBlue fill:#dbeafe,stroke:#2563eb,stroke-width:1.5px,color:#172554
classDef toneAmber fill:#fef3c7,stroke:#d97706,stroke-width:1.5px,color:#78350f
classDef toneMint fill:#dcfce7,stroke:#16a34a,stroke-width:1.5px,color:#14532d
classDef toneRose fill:#ffe4e6,stroke:#e11d48,stroke-width:1.5px,color:#881337
classDef toneIndigo fill:#e0e7ff,stroke:#4f46e5,stroke-width:1.5px,color:#312e81
classDef toneTeal fill:#ccfbf1,stroke:#0f766e,stroke-width:1.5px,color:#134e4a
class node_front_form,node_front_script,node_user toneBlue
class node_flask_app,node_validation,node_prediction_loader toneAmber
class node_model_pipeline,node_training_notebook,node_heart_dataset,node_golden_dataset toneMint
```

------

### Algumas fontes de informação usadas:
- [O que é treinamento de modelo?](https://www.ibm.com/br-pt/think/topics/model-training)
- [Cinco tipos de aprendizado de máquina para conhecer](https://www.ibm.com/br-pt/think/topics/machine-learning-types#1694164798)
- grokking - Deep Learning - Andrew W. Trask - 2019 Ed. Manning Publications Co.
- Engenharia de Software para Ciência de Dados - Um guia de boas práticas com ênfase na construção de sistemas de Machine Learning em Python - CAPÍTULO 13 -
  ARQUITETURA DE SISTEMAS DE SOFTWARE INTELIGENTES - MARCOS KALINOWSKI, TATIANA ESCOVEDO HUGO VILLAMIZAR E HÉLIO LOPES
  - VScode, codex e Github-Copilot  foram usados para o desenvolvimento e pesquisa.

[Índice](#Índice)
