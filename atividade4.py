from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif, SequentialFeatureSelector, SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.compose import ColumnTransformer

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time

def loadChessDataSet():
    features_names = []

    for i in range(36): # Criando os nomes das colunas e uma classe 
        name = f"feature_{i+1}"
        features_names.append(name)

    column_names = features_names + ["Class"]

    df = pd.read_csv("chess.dat", header = None, comment = "@", names = column_names, dtype = str) # Leitura do arquivo

    df.dropna(inplace = True)

    # Separa as features e o target 
    x = df.drop(columns = "Class")
    y_temporary = df["Class"]

    print("Executando a Análise do Target")
    print(y_temporary.value_counts(normalize = True))

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_temporary)

    print(f"As Classes originais: {label_encoder.classes_} foram mapeadas para: {np.unique(y)}")

    categorical_features = x.columns.tolist() # Todas as features são catégoricas

    print(f"Features catégoricas: {categorical_features}")

    return x, y, categorical_features, label_encoder.classes_

def splitDataSet(x, y):
    # Separa os conjuntos em treino e teste nas proporções 70/30

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.3, random_state = 42, stratify = y)

    print(f"São {len(x_train)} amostras de treino e {len(x_test)} amostras de teste")

    return x_train, x_test, y_train, y_test

def doSelectionOrExtraction(x_train, x_test, y_train, y_test, categorical_features, class_names):
    results = []
    classification_reports = {} # Armazena o relatório de classificação
    confusion_matrixes = {} # Armaenza as matrizes de confusão
    scenarios = {} # Armazena cada resultado de pipeline

    # Definindo o classificador
    knn = KNeighborsClassifier(n_neighbors = 5)

    # Definindo o pré processador
    preprocessor = Pipeline(steps = [("Encoder", OneHotEncoder(handle_unknown = "ignore", sparse_output = False)), ("Scaler", StandardScaler())])

    scenarios["Caso_Base"] = Pipeline(steps = [("Pre-processador", preprocessor), ("KNN", knn)])

    for k in [20, 40, 60]:
        scenarios[f"Filtro (Seleção do melhor k = {k})"] = Pipeline(steps = [("Pre-processador", preprocessor), ("Seleção", SelectKBest(f_classif, k = k)), ("KNN", knn)])

    k_sfs = 10 

    # Utilizando Forward Selection
    sfs_with_forward_selection = SequentialFeatureSelector(knn, n_features_to_select = k_sfs, direction = "forward", n_jobs = -1, cv = 2)
    scenarios[f"Wrapper com SFS Forward k = {k_sfs}"] = Pipeline(steps = [("Pre-processador", preprocessor), ("Seleção", sfs_with_forward_selection), ("KNN", knn)])

    # Utilizando Backward Selection
    sfs_with_backward_selection = SequentialFeatureSelector(knn, n_features_to_select = k_sfs, direction = "backward", n_jobs = -1, cv = 2)
    scenarios[f"Wrapper com SFS Backward k = {k_sfs}"] = Pipeline(steps = [("Pre-processador", preprocessor), ("Seleção", sfs_with_backward_selection), ("KNN", knn)])

    # Utilizando L1 para selecionar as features
    l1 = LogisticRegression(penalty = "l1", solver = "liblinear", random_state = 42, C = 0.5, max_iter = 200)
    scenarios["Integração com L1"] = Pipeline(steps = [("Pre-processador", preprocessor), ("Seleção", SelectFromModel(l1, prefit = False)), ("KNN", knn)])

    # Utilizando a Redução da Dimensionalidade
    for i in [2, 5, 10, 20, 50]:
        scenarios[f"Extração de n = {i} features"] = Pipeline(steps = [("Pre-processador", preprocessor), ("Seleção", PCA(n_components = i)), ("KNN", knn)])

    # Inicializa por segurança
    baseline_number_of_features = 0

    # Executando o Pipeline
    for name, pipeline in scenarios.items():
        print(f"Executando: {name}\n")

        start = time.time()
        
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)

        end = time.time()

        execution_time = end - start

        accuracy = accuracy_score(y_test, predictions) # Coletando a Acurácia
        f1 = f1_score(y_test, predictions, average = "weighted") # Coletando o F1-Score

        confusion_matrixes[name] = confusion_matrix(y_test, predictions) # Definindo a matriz de confusão
        classification_reports[name] = classification_report(y_test, predictions, target_names = class_names) # Definindo os relatórios de classificação

        # Descobrindo o número de features
        number_of_features = 0

        if name == "Caso_Base":
            number_of_features = pipeline.named_steps['Pre-processador'].named_steps['Encoder'].get_feature_names_out().shape[0]
            baseline_number_of_features = number_of_features

        elif name.startswith("Filtro"):
            number_of_features = pipeline.named_steps["Seleção"].k
        
        elif name.startswith("Wrapper"):
            number_of_features = pipeline.named_steps["Seleção"].n_features_to_select_

        elif name.startswith("Integração"):
            selector_model = pipeline.named_steps["Seleção"]
            number_of_features = selector_model.get_support().sum()

        elif name.startswith("Extração"):
            number_of_features = pipeline.named_steps["Seleção"].n_components_

        # Salvando os resultados
        results.append({
            "Metodo": name,
            "Acurácia": accuracy,
            "F1-Score": f1,
            "Tempo(s)": execution_time,
            "Total_Features": int(number_of_features)
        })

    results.append({"Metodo": "Original", "Total_Features": len(categorical_features)})

    print(f"dataset original tinha {len(categorical_features)} features categóricas.")
    print(f"Após o OneHotEncoding, o baseline usa {baseline_number_of_features} features numéricas.")

    results_df = pd.DataFrame(results).fillna(0)

    return results_df, classification_reports, confusion_matrixes

def analyze(results_df, reports, matrixes): #Função para exibir os resultados em tabela
    print("Tabela dos Resultados:\n")

    results_df_sorted = results_df.sort_values(by = "F1-Score", ascending = False)
    
    print(results_df_sorted.to_markdown(floatfmt = ".4f", index = False))

    print("Relatórios de Classificação e Matrizes de Confusão\n")

    for metodo, relatorio in reports.items():
        print(f"Resultados para: {metodo}\n")
        print("Relatório de Classificação:")
        print(relatorio)
        print("\nMatriz de Confusão:")
        print(f"{matrixes[metodo]}\n")

def plotAdjustments(df, metric_name, title, palette):
    if metric_name != "Total_Features": # Filtra o data set original
        df = df[df["Metodo"] != "Original"]

    methods = df["Metodo"]
    number_of_methods = len(methods)

    x_positions = np.arange(number_of_methods)

    colors = plt.get_cmap(palette, number_of_methods)

    figure, ax = plt.subplots(figsize = (16, 8))

    values = df[metric_name]

    ax.bar(x_positions, values, width = 0.6, color = [colors(i) for i in range(number_of_methods)])
    ax.set_title(title, fontsize = 16)
    ax.set_ylabel(metric_name)
    ax.set_xlabel("Estratégia de Seleção/Extração de Features")  
    ax.set_xticks(x_positions)
    ax.set_xticklabels(methods, rotation = 45, ha = "right")

    ax.grid(axis = "y", linestyle = "--", alpha = 0.7)

    min_value = df[metric_name].min() * 0.9
    max_value = df[metric_name].max() * 1.05

    if metric_name == "Tempo(s)" or metric_name == "Total_Features": # Se for tempo ou o total de features tem que começar no 0, apenas medida de segurança
        min_value = 0

    ax.set_ylim(min_value, max_value)

    for i, j in enumerate(values):
        if metric_name == "Total_Features":
            ax.text(i, j + (max_value) * 0.01, str(j), ha = "center")

        elif metric_name == "Tempo(s)":
            ax.text(i, j + (max_value * 0.01), f"{j:.4f}s", ha = "center")

        else:
            ax.text(i, j + (max_value * 0.01), f"{j:.4f}", ha = "center")

    filename = f"{title.lower().replace(' ', '_').replace('(', '').replace(')', '')}.png"
    
    plt.savefig(filename, bbox_inches = "tight")
    plt.close(figure)

def plot(results_df):
    print(f"Plotando os resultados\n")

    df_sorted_metrics = results_df.sort_values(by = "F1-Score", ascending = False) # Ordena pelo F1-Score
    df_sorted_features = results_df.sort_values(by = "Total_Features", ascending = False) # Ordena pelo total de features

    plotAdjustments(df_sorted_metrics, "Acurácia", "Acurácia por Estratégia", "viridis")
    plotAdjustments(df_sorted_metrics, "F1-Score", "F1-Score por Estratégia", "plasma")
    plotAdjustments(df_sorted_features, "Total_Features", "Nº de Features por Estratégia", "cividis")

    # Vamos plotar os gráficos de tempo 2x, uma com todos os Metódos e outra excluindo os Wrappers e a Baseline pois eles são muito demorados
    fast_methods_df = results_df[~results_df["Metodo"].str.contains("Wrapper|Caso_Base")]
    fast_methods_df = fast_methods_df.sort_values(by = "Tempo(s)", ascending = False)

    plotAdjustments(fast_methods_df, "Tempo(s)", "Tempo (s) por Estratégia sem Wrapper e Caso_Base", "inferno") 
    plotAdjustments(df_sorted_metrics, "Tempo(s)", "Tempo (s) por Estratégia", "magma") # Geração com todos os metódos

x, y, categorical_features, class_names = loadChessDataSet()

print("Dataset pronto")

x_train, x_test, y_train, y_test = splitDataSet(x, y)

print("Dataset dividido")

results_df, classification_reports, confusion_matrixes = doSelectionOrExtraction(x_train, x_test, y_train, y_test, categorical_features, class_names)

analyze(results_df, classification_reports, confusion_matrixes)

plot(results_df)
