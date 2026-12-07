## O método visual criado por Louis Dorard 
O termo selecionado refere-se ao **Machine Learning Canvas** (ou Canvas de Aprendizado de Máquina), um método visual criado por Louis Dorard em 2016 para planejar projetos de Inteligência Artificial. [Machine Learning Canvas-página oficial ](https://www.ownml.co/machine-learning-canvas)

Assim como o *Business Model Canvas* ajuda a desenhar um plano de negócios em uma única folha, o modelo de Louis Dorard serve para traduzir um problema do mundo real (no caso dessa página, prever doenças cardíacas) em um problema técnico que o computador consiga resolver.

A estrutura se divide em quatro grandes pilares que conectam a necessidade do usuário à execução técnica:

### 1. O Centro: A Proposta de Valor (Value Proposition)

É o coração do quadro e responde à pergunta: **por que estamos fazendo isso e quem ganha com isso?**

* **Na prática:** Não basta criar um código que acerta 90% das vezes se ninguém sabe como usá-lo.
* **Exemplo (Predição Cardíaca):** O valor não é "ter um algoritmo de IA", mas sim "ajudar médicos de um pronto-socorro a identificar rapidamente pacientes com alto risco de infarto para priorizar o atendimento".

### 2. O Lado Direito: A Predição (O que o sistema faz no dia a dia)

Foca no momento em que o modelo já está pronto e funcionando na vida real.

* **Tarefa de Machine Learning (ML Task):** Define o tipo de resposta que a máquina precisa dar (ex: responder "sim ou não", classificar em categorias ou prever um número).
* **Decisões (Decisions):** Como o resultado da máquina vira uma ação humana ou automática.
* **Exemplo:** O sistema recebe os exames de um paciente novo. A *tarefa* é classificar entre "Risco Alto" ou "Risco Baixo". A *decisão* tomada a partir disso é encaminhar o paciente imediatamente para um cardiologista.

### 3. O Lado Esquerdo: O Aprendizado (Como a máquina estuda)

Foca nos bastidores: o que o computador precisa para aprender a fazer essas previsões.

* **Fontes de Dados (Data Sources):** De onde vêm as informações brutas (prontuários, exames de sangue, histórico familiar).
* **Coleta de Dados (Data Collection):** Como capturar e organizar esses dados de forma contínua para que o sistema continue aprendendo e não fique desatualizado.
* **Features (Atributos):** São as pistas específicas que o modelo usa para tomar a decisão.
* **Exemplo:** Para prever problemas no coração, os *dados* vêm do banco de dados do hospital, e as *features* (pistas) escolhidas são idade, pressão arterial, nível de colesterol e se a pessoa fuma.

### 4. A Base: A Avaliação (Como saber se deu certo)

Fica na parte inferior do quadro e mede o sucesso do projeto tanto tecnicamente quanto na vida real.

* **Avaliação Offline:** Testes feitos no computador antes de lançar o sistema, usando dados antigos para ver se a máquina acerta.
* **Avaliação Live (Ao Vivo):** O impacto real depois que o sistema começa a ser usado no dia a dia.
* **Exemplo:** Na *avaliação offline*, verificamos se o modelo acertou os diagnósticos de 1.000 pacientes do ano passado. Na *avaliação ao vivo*, medimos se o tempo de espera para atendimento de emergência realmente diminuiu no hospital após a implantação do sistema.

---

Em resumo, o modelo de Louis Dorard garante que a equipe de tecnologia não fique perdida apenas programando, mantendo o foco em **quais dados são necessários**, **qual decisão será tomada** e **qual benefício real será gerado**.

<img width="664" height="504" alt="image" src="https://github.com/user-attachments/assets/b29fe2c3-1c89-41d6-838b-efc8cb06f7a6" />
