############ Trabalho Teoria de Aprendizagem Estatística ############
*
# Realizado por: Ana Rocha & Vânia Pereira
# Data: 30/04/25
*
#####################################################################

library(survival)
library(caret)
library(randomForest)
library(GGally)
library(ggplot2)
library(rpart)
library(rpart.plot)
library(glmnet)
library(pROC)
?gbsg
str(gbsg)

attach(gbsg)

#gbsg$status <- factor(gbsg$status, labels = c("Alive without recurrence", "Recurrence or death"))
gbsg$meno <- factor(gbsg$meno, labels = c("Pre", "Post"))    
gbsg$hormon <- factor(gbsg$hormon, labels = c("No", "Yes"))  
gbsg$grade <- factor(gbsg$grade, labels = c("1", "2", "3"))
gbsg$status <- factor(gbsg$status, labels = c("NoRecurrence", "Recurrence"))
any(is.na(gbsg))

str(gbsg)

#***************************************************************************************#
#Análise exploratória
#***************************************************************************************#

#Verificar distribuição das idades

summary(gbsg$age)

#idades por status

boxplot(age ~ status, data = gbsg, main = "Idade por Status", xlab = "Status", ylab = "Idade")


#Matriz de correlação entre variáveis quantitativas

vars_quant <- gbsg[, c("age", "size", "nodes", "pgr", "er", "rfstime")]

ggpairs(
  vars_quant,
  title = "Matriz de correlação entre variáveis quantitativas",
  upper = list(continuous = wrap("cor", size = 3, colour = "black")),
  lower = list(continuous = wrap("points", alpha = 0.5)),
  diag = list(continuous = wrap("densityDiag"))
) +
theme_minimal() +
theme(
  plot.title = element_text(hjust = 0.5)
)


#Distribuição de recidiva por tratamento hormonal

table(gbsg$hormon, gbsg$status)

ggplot(gbsg, aes(x = hormon, fill = status)) +
  geom_bar(position = "fill") +
  labs(x = "Tratamento hormonal", y = "Proporção", fill = "Status",
       title = "Proporção de recidiva por tratamento hormonal") +
  scale_y_continuous(labels = scales::percent)


#Número de gânglios linfáticos positivos por Grau histológico e estado de recidiva

# Criar gráfico

ggplot(gbsg, aes(x = grade, y = nodes, color = status)) +
  geom_jitter(width = 0.2, alpha = 0.6) +
  labs(
    title = "Nº de Gânglios Positivos por Grau Histológico e Status",
    x = "Grau Histológico",
    y = "Nº de Gânglios"
  ) +
  theme_minimal()


#Distribuição do tamanho do tumor por grau histológico e estado de recidiva na base 

# Criar o gráfico boxplot
ggplot(gbsg, aes(x = grade, y = size, fill = status)) +
  geom_boxplot(position = position_dodge(0.8), alpha = 0.8) +
  labs(
    title = "Tamanho do Tumor por Grau Histológico e Status",
    x = "Grau Histológico",
    y = "Tamanho (mm)"
  ) +
  theme_minimal()

#***************************************************************************************#
#Treino dos modelos
#***************************************************************************************#

## Divisão dos dados para treino e teste ##

#K-fold cross-validation

set.seed(123)

treino <- trainControl(method = "cv",
                       number = 10,
                       classProbs = TRUE,
                       summaryFunction = twoClassSummary,
                       savePredictions = "final"
)


#***************************************************************************************#
  ## Treinar utilizando Regressão logística ##

# Remover variáveis irrelevantes
gbsg_modelo <- gbsg[, !(names(gbsg) %in% c("pid", "rfstime"))]

set.seed(123)

modelo_log <- train(
  status ~ .,
  data = gbsg_modelo,
  method = "glm",
  family = "binomial",
  trControl = treino,
  metric = "ROC"
)

print(modelo_log)
summary(modelo_log$finalModel)

modelo_log$results
modelo_log$results$Accuracy

# Obter as previsões da validação cruzada
tabela_conf <- confusionMatrix(modelo_log$pred$pred, modelo_log$pred$obs)

# Ver a acurácia
tabela_conf$overall["Accuracy"]

# Curva ROC da validação cruzada (opcional)
roc_obj <- roc(modelo_log$pred$obs, modelo_log$pred$Recurrence)
plot(roc_obj, main = "Curva ROC - Regressão Logística", col = "gray")
auc(roc_obj)


#***************************************************************************************#
  ## Treinar utilizando árvores de decisão ##

set.seed(123)

modeloArvore <- train(
  status ~ . - pid - rfstime,
  data = gbsg,
  method = "rpart",
  trControl = treino,     
  metric = "ROC",         
  tuneLength = 10       
)

modeloArvore$bestTune #o melhor cp
plot(modeloArvore)

set.seed(123)

modeloArvore <- train(
  status ~. -pid -rfstime,
  data = gbsg,
  method = "rpart",
  trControl = treino,
  metric = "ROC",
  tuneGrid = data.frame(cp = 0.02)
)

print(modeloArvore)

#Matriz de confusão
confArvore <- confusionMatrix(
  data = modeloArvore$pred$pred,
  reference = modeloArvore$pred$obs
)

confArvore$overall["Accuracy"]

#gráfico
rpart.plot(modeloArvore$finalModel) 

#**************************************************************************#
  ## Treinar utilizando random forest ##
  
set.seed(123)

modeloRForest <- train(
    status ~. -pid -rfstime,
    data = gbsg,
    method = "rf",
    trControl = treino,
    metric = "ROC"
  )

print(modeloRForest)

#Matriz de confusão
confRF <- confusionMatrix(modeloRForest$pred$pred, modeloRForest$pred$obs)
confRF$overall["Accuracy"]
subset(modeloRForest$results, mtry == modeloRForest$bestTune$mtry)

#Ver parâmetros do modelo
modeloRForest$finalModel

#Ver importância das variáveis 
importance(modeloRForest$finalModel)
  
#Visualizar as variáveis ordenadas por importância
varImpPlot(modeloRForest$finalModel, type = 2,main = "Importância das Variáveis")

#****************************************************************************************#
 ## Escolher as variáveis mais importantes - Método de LASSO ##

set.seed(123)

modelo_lasso <- train(
  status ~ . - pid - rfstime,
  data = gbsg,
  method = "glmnet",
  trControl = treino,
  tuneGrid = expand.grid(
    alpha = 1,                    
    lambda = seq(0.0001, 0.1, length = 100)  # valores de penalização
  ),
  metric = "ROC"  
)

print(modelo_lasso)
modelo_lasso$bestTune
coef(modelo_lasso$finalModel, modelo_lasso$bestTune$lambda)


#****************************************************************************************#

#Associação entre variáveis clínicas e o desfecho clínico

library(car)

# Lista de variáveis contínuas
variaveis_continuas <- c("age", "size", "nodes", "pgr", "er")

# Funções auxiliares
teste_normalidade <- function(x, grupo) {
  p_norm <- shapiro.test(x[grupo == "NoRecurrence"])$p.value
  p_norm2 <- shapiro.test(x[grupo == "Recurrence"])$p.value
  return(c(p_norm, p_norm2))
}

teste_homocedasticidade <- function(x, grupo) {
  p_levene <- leveneTest(x ~ grupo)$"Pr(>F)"[1]
  return(p_levene)
}

# Aplicar testes
resultados <- data.frame(
  Variável = variaveis_continuas,
  Normalidade_NoRecurrence = NA,
  Normalidade_Recurrence = NA,
  Homocedasticidade = NA,
  Teste_Sugerido = NA
)

for (i in 1:length(variaveis_continuas)) {
  var <- variaveis_continuas[i]
  normalidade <- teste_normalidade(gbsg_modelo[[var]], gbsg_modelo$status)
  homocedasticidade <- teste_homocedasticidade(gbsg_modelo[[var]], gbsg_modelo$status)
  
  resultados$Normalidade_NoRecurrence[i] <- ifelse(normalidade[1] > 0.05, "Sim", "Não")
  resultados$Normalidade_Recurrence[i] <- ifelse(normalidade[2] > 0.05, "Sim", "Não")
  resultados$Homocedasticidade[i] <- ifelse(homocedasticidade > 0.05, "Sim", "Não")
  
  if (all(normalidade > 0.05) & homocedasticidade > 0.05) {
    resultados$Teste_Sugerido[i] <- "Paramétrico (t-teste)"
  } else {
    resultados$Teste_Sugerido[i] <- "Não paramétrico (Mann-Whitney)"
  }
}

# Ver resultados
print(resultados)

# testes de Mann-Whitney
wilcox.test(age ~ status, data = gbsg_modelo)
wilcox.test(size ~ status, data = gbsg_modelo)
wilcox.test(nodes ~ status, data = gbsg_modelo)
wilcox.test(pgr ~ status, data = gbsg_modelo)
wilcox.test(er ~ status, data = gbsg_modelo)

# Para 'grade' (3 níveis)
table_grade <- table(gbsg_modelo$grade, gbsg_modelo$status)
chisq.test(table_grade)

# Para 'hormon' (2 níveis)
table_hormon <- table(gbsg_modelo$hormon, gbsg_modelo$status)
chisq.test(table_hormon)  # ou fisher.test(table_hormon) se algum valor for <5

# Para 'meno' (2 níveis)
table_meno <- table(gbsg_modelo$meno, gbsg_modelo$status)
chisq.test(table_meno)    # ou fisher.test(table_meno)