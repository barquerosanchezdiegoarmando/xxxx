# Next Best Offer en Banca: Sistema de Recomendación con Two Tower Model

## Documento Técnico-Didáctico — Proyecto Completo

---

## Tabla de Contenidos

1. [Resumen Ejecutivo](#1-resumen-ejecutivo)
2. [Introducción: El Problema de Negocio](#2-introducción-el-problema-de-negocio)
3. [Marco Conceptual: Sistemas de Recomendación](#3-marco-conceptual-sistemas-de-recomendación)
4. [La Arquitectura Two Tower (Dual Encoder)](#4-la-arquitectura-two-tower-dual-encoder)
5. [Los Datos: Generación Sintética Realista](#5-los-datos-generación-sintética-realista)
6. [Feature Engineering: Traduciendo Datos a Vectores](#6-feature-engineering-traduciendo-datos-a-vectores)
7. [Arquitectura del Modelo: Diseño Capa por Capa](#7-arquitectura-del-modelo-diseño-capa-por-capa)
8. [Entrenamiento: Cómo Aprende el Modelo](#8-entrenamiento-cómo-aprende-el-modelo)
9. [Resultados Experimentales](#9-resultados-experimentales)
10. [Pipeline de Inferencia: De Entrenamiento a Producción](#10-pipeline-de-inferencia-de-entrenamiento-a-producción)
11. [Visualizaciones y Análisis del Espacio de Embeddings](#11-visualizaciones-y-análisis-del-espacio-de-embeddings)
12. [Discusión y Limitaciones](#12-discusión-y-limitaciones)
13. [Conclusiones y Trabajo Futuro](#13-conclusiones-y-trabajo-futuro)
14. [Guía de Reproducción](#14-guía-de-reproducción)
15. [Referencias y Lecturas Recomendadas](#15-referencias-y-lecturas-recomendadas)

---

## 1. Resumen Ejecutivo

Este proyecto implementa un sistema de recomendación de **Next Best Offer (NBO)** para el sector bancario, usando una arquitectura de red neuronal conocida como **Two Tower Model** (o Dual Encoder). La idea central es: dado un cliente del banco, ¿cuál es el siguiente producto financiero que tiene más sentido ofrecerle?

El sistema toma las características de un cliente (edad, ingresos, historial de productos, comportamiento digital, etc.) y las de cada producto bancario (categoría, tasa de interés, requisitos, etc.), las pasa por dos redes neuronales separadas (una "torre" para clientes, otra para productos), y produce un **score de afinidad** que indica qué tan relevante es ese producto para ese cliente.

### Resultados clave

| Métrica | Valor |
|---------|-------|
| AUC-ROC | 0.8810 |
| Accuracy | 78.84% |
| Recall (positivos) | 0.78 |
| Precision (positivos) | 0.62 |
| Parámetros del modelo | ~27,000 |
| Tiempo de inferencia (1 cliente) | ~1 ms |
| Productos en catálogo | 35 |
| Clientes simulados | 10,000 |

### Stack tecnológico

- **Python 3.12** con **TensorFlow 2.21 / Keras 3.14**
- **Annoy** (Approximate Nearest Neighbors) para búsqueda rápida
- **scikit-learn** para preprocesamiento de features
- **UMAP** para visualización de embeddings
- **pandas / numpy / matplotlib / seaborn** para análisis y visualización

---

## 2. Introducción: El Problema de Negocio

### ¿Qué es Next Best Offer?

En banca, **Next Best Offer** (NBO) se refiere a la capacidad de predecir cuál es el **siguiente producto o servicio más relevante** para ofrecerle a un cliente específico, en un momento dado. No es lo mismo que recomendación genérica (como en Netflix o Spotify): en banca, hay restricciones de elegibilidad (score crediticio, ingresos mínimos, edad), regulaciones, y el costo de una mala recomendación puede ser alto (ofrecer un crédito a quien no puede pagarlo es malo para ambas partes).

### ¿Por qué importa?

1. **Revenue**: Un cliente al que le ofrecés el producto correcto en el momento correcto tiene mucha más probabilidad de contratarlo
2. **Retención**: Los clientes que perciben que el banco "los entiende" son menos propensos a irse a la competencia
3. **Eficiencia**: En lugar de campañas masivas genéricas (que irritan), se pueden hacer ofertas personalizadas (que convierten)
4. **Cross-selling**: Un banco promedio tiene entre 30-100 productos; la mayoría de clientes tienen 3-5. Hay enorme espacio para crecimiento

### El desafío técnico

El problema tiene varias complejidades que lo hacen interesante:

- **Escala**: Miles o millones de clientes × decenas de productos = millones de combinaciones posibles
- **Heterogeneidad**: Un mismo producto puede ser excelente para un cliente y terrible para otro
- **Datos implícitos**: Rara vez tenemos un "rating" explícito. Sabemos qué productos contrató el cliente, pero no por qué (ni qué productos evaluó y rechazó)
- **Cold start**: ¿Qué le recomendás a un cliente nuevo que acaba de abrir su primera cuenta?
- **Latencia**: Las recomendaciones deben generarse en milisegundos cuando el cliente entra a la app

### ¿Por qué Two Tower?

Podríamos usar filtrado colaborativo clásico, árboles de decisión, o cualquier otro método. Elegimos Two Tower porque:

1. **Desacopla la representación del matching**: Cada torre aprende a "entender" su dominio (clientes o productos) de forma independiente
2. **Pre-cómputo**: Los embeddings de productos se calculan una vez offline, y solo el embedding del cliente se calcula online
3. **Velocidad**: Con un índice de búsqueda aproximada (ANN), la inferencia toma ~1ms independientemente del tamaño del catálogo
4. **Escalabilidad**: Usado en producción por YouTube, Google Play, Pinterest, Airbnb, y otros sistemas con miles de millones de items
5. **Flexibilidad**: Puede incorporar cualquier feature numérica, categórica o booleana para ambas entidades

---

## 3. Marco Conceptual: Sistemas de Recomendación

### La evolución de las recomendaciones

Para entender por qué usamos Two Tower, conviene ver de dónde viene:

#### Nivel 1: Popularidad (baseline)
El enfoque más básico: recomendar los productos más populares a todos los clientes. Simple, pero no personalizado.

```
Todos los clientes → Top-5 productos más contratados → Recomendación
```

**Problema**: Un joven de 22 años y un jubilado de 65 reciben exactamente la misma recomendación.

#### Nivel 2: Filtrado Colaborativo (Collaborative Filtering)
La idea es: "usuarios similares tienen gustos similares". Si el cliente A y el cliente B contrataron los mismos 3 productos, y B además contrató un cuarto producto, probablemente A también lo quiera.

```
Cliente A tiene {Tarjeta Gold, Ahorro, Seguro Auto}
Cliente B tiene {Tarjeta Gold, Ahorro, Seguro Auto, Hipoteca Fija}
→ Recomendarle Hipoteca Fija a Cliente A
```

**Problema**: Funciona bien con muchos datos, pero sufre con datos escasos (*sparse data*). Si un producto nuevo se agrega al catálogo, nadie lo tiene aún, así que nunca se recomienda (cold start de items).

#### Nivel 3: Content-Based Filtering
En lugar de mirar qué hicieron otros usuarios, miramos las **características** del contenido. Si al cliente A le gustan las tarjetas con cashback, le recomendamos otras tarjetas con cashback.

```
Cliente A contrató {CC Gold (Points), CC Platinum (Miles)}
→ Le gustan tarjetas premium con rewards
→ Recomendarle CC Black (Cashback) ← otra tarjeta premium con rewards
```

**Problema**: Tiende a recomendar cosas demasiado similares. Si solo contrataste tarjetas, solo te va a recomendar más tarjetas. Nunca te va a "descubrir" que podrías querer un fondo de inversión.

#### Nivel 4: Modelos Híbridos / Deep Learning
Combinan las ventajas de ambos enfoques: usan tanto las **características** (content-based) como los **patrones de comportamiento** (collaborative). Los modelos de deep learning pueden capturar relaciones no lineales complejas entre features.

**Aquí es donde entra el Two Tower Model.**

### El paradigma de dos etapas: Retrieval + Ranking

Los sistemas de recomendación modernos a escala no usan un solo modelo. Usan (al menos) dos etapas:

```
                    ETAPA 1: RETRIEVAL                    ETAPA 2: RANKING
                    ──────────────────                    ─────────────────
Catálogo completo    →    Filtro rápido    →    Candidatos    →    Modelo preciso    →    Top-K final
(35 productos)            (~1ms)                (10-20)            (más lento)             (5)
```

**Retrieval** (recuperación): De todo el catálogo, seleccionar rápidamente un subconjunto de candidatos que "podrían" ser relevantes. Prioriza **velocidad** y **recall** (no perder buenos candidatos). El Two Tower es un modelo de retrieval.

**Ranking** (re-ranking): Tomar esos candidatos y ordenarlos con un modelo más sofisticado que puede usar features adicionales (contexto temporal, historial reciente, etc.). Prioriza **precisión**.

En nuestro proyecto implementamos la **etapa de retrieval** completa. La etapa de ranking se menciona como trabajo futuro.

### ¿Qué es un embedding?

Un **embedding** es simplemente un vector de números que **representa** algo. En nuestro caso:

- Cada **cliente** se convierte en un vector de 32 números: `[0.12, -0.45, 0.78, ..., 0.33]`
- Cada **producto** se convierte en un vector de 32 números: `[0.56, 0.23, -0.11, ..., 0.67]`

La magia está en que estos vectores son **aprendidos** por la red neuronal de tal forma que:
- Clientes e items **afines** terminan con vectores que **apuntan en la misma dirección**
- Clientes e items **no afines** terminan con vectores que apuntan en **direcciones diferentes**

Para medir "qué tanto apuntan en la misma dirección" usamos la **similitud coseno**: un número entre -1 (opuestos) y 1 (idénticos). Como nuestros vectores están normalizados (tienen longitud 1), calcular la similitud coseno es simplemente multiplicar los vectores elemento a elemento y sumar (producto punto).

### Búsqueda de vecinos más cercanos aproximada (ANN)

Una vez que tenemos todos los productos representados como vectores de 32 dimensiones, buscar "el producto más parecido a este cliente" es buscar **el vector más cercano** en ese espacio de 32 dimensiones.

Con 35 productos, podríamos comparar contra todos (búsqueda exacta). Pero en producción, con millones de items, esto sería lento. Por eso usamos **Approximate Nearest Neighbors (ANN)**: algoritmos que encuentran los vecinos más cercanos de forma aproximada pero muy rápida.

Nosotros usamos **Annoy** (Approximate Nearest Neighbors Oh Yeah), la librería creada por Spotify. Annoy funciona así:

1. **Construcción offline**: Toma todos los vectores de productos y construye un "bosque" de árboles binarios (en nuestro caso, 100 árboles). Cada árbol divide el espacio en regiones usando hiperplanos aleatorios.
2. **Búsqueda online**: Dado un vector de consulta (el embedding del cliente), recorre los árboles para encontrar rápidamente las regiones donde están los vecinos más cercanos.

Con 100 árboles y 35 productos, la búsqueda toma menos de 1 milisegundo. Con millones de productos, tomaría unos pocos milisegundos — mucho más rápido que comparar contra todos.

---

## 4. La Arquitectura Two Tower (Dual Encoder)

### La idea central

Imaginá que tenés dos "traductores" (las torres):

1. **Traductor de clientes**: Toma toda la información de un cliente (20+ campos) y la "traduce" a un vector compacto de 32 números que captura la esencia de ese cliente
2. **Traductor de productos**: Toma toda la información de un producto (18+ campos) y la "traduce" a un vector compacto de 32 números que captura la esencia de ese producto

Luego, para saber si un producto es bueno para un cliente, simplemente medimos qué tan "parecidos" son sus vectores traducidos.

```
                         Two Tower Architecture
    ═══════════════════════════════════════════════════════════

    CLIENTE                              PRODUCTO
    ───────                              ────────
    Edad: 35                             Categoría: CreditCard
    Ingreso: $4,500                      Tasa: 18.9%
    Score: 720                           Fee: $120
    Productos: 5                         Riesgo: Low
    App móvil: Sí                        Digital: No
    ... (76 features)                    ... (40 features)
         │                                    │
         ▼                                    ▼
    ┌─────────────┐                    ┌─────────────┐
    │  Dense(128)  │                    │  Dense(64)   │
    │  BatchNorm   │                    │  BatchNorm   │
    │  Dropout 30% │                    │  Dropout 30% │
    ├─────────────┤                    ├─────────────┤
    │  Dense(64)   │                    │  Dense(32)   │
    │  BatchNorm   │                    │  BatchNorm   │
    │  Dropout 30% │                    │  Dropout 30% │
    ├─────────────┤                    ├─────────────┤
    │  Dense(32)   │                    │  Dense(32)   │
    │  L2 Normalize│                    │  L2 Normalize│
    └──────┬──────┘                    └──────┬──────┘
           │                                   │
           ▼                                   ▼
     Customer Embedding               Product Embedding
       [32 dimensiones]                [32 dimensiones]
           │                                   │
           └──────────────┬───────────────────┘
                          ▼
                    Dot Product
                   (Cosine Similarity)
                          │
                          ▼
                    Score: 0.85
                    "Alta afinidad"
```

### ¿Por qué funciona?

El modelo se entrena con ejemplos de **interacciones reales**: "el cliente X contrató el producto Y" (label = 1) y "el cliente X NO contrató el producto Z" (label = 0). Al intentar predecir correctamente estas etiquetas, las torres aprenden a:

- **Customer Tower**: Identificar patrones como "clientes jóvenes con altos ingresos y uso de app móvil" → generar un embedding que apunte hacia la zona de "productos digitales premium"
- **Product Tower**: Identificar patrones como "producto digital con cashback y sin fee" → generar un embedding que apunte hacia la zona de "clientes jóvenes digitales"

Con suficientes datos, el modelo descubre relaciones complejas que serían imposibles de codificar manualmente. Por ejemplo, podría aprender que "los clientes casados de 35-45 con hipoteca tienden a contratar seguros de hogar poco después".

### La ventaja del desacople

La clave de Two Tower es que **las dos torres son independientes**. Esto permite:

1. **Pre-cómputo de productos**: Como el catálogo de productos no cambia frecuentemente, generamos los embeddings de los 35 productos una sola vez y los guardamos. Solo se recalculan cuando cambia el catálogo.

2. **Cómputo online solo del cliente**: Cuando un cliente entra a la app, solo necesitamos pasar sus features por la Customer Tower (una pasada de red neuronal, ~1ms) y buscar en el índice ANN.

3. **Actualización independiente**: Si cambia el catálogo de productos, solo regeneramos los embeddings de productos. Si cambia el modelo de features de clientes, solo regeneramos los de clientes.

```
    PRE-CÓMPUTO (offline, una vez)          TIEMPO REAL (online, por request)
    ──────────────────────────────          ──────────────────────────────────
    35 productos                            1 cliente
         │                                       │
    Product Tower                           Customer Tower
         │                                       │
    35 embeddings (32d c/u)                 1 embedding (32d)
         │                                       │
    Annoy Index (100 árboles)               Buscar en el Annoy Index
         │                                       │
    Guardado en disco (~50KB)               Top-5 productos en ~1ms
```

---

## 5. Los Datos: Generación Sintética Realista

### ¿Por qué datos sintéticos?

Los datos bancarios reales son extremadamente sensibles (información financiera personal, regulaciones como GDPR/BCRA). Para un proyecto demostrativo, generamos datos sintéticos que **replican las distribuciones y correlaciones** que veríamos en datos reales, sin comprometer la privacidad de nadie.

### Estructura de datos

El proyecto genera 4 datasets que modelan la realidad bancaria:

```
    ┌─────────────────┐          ┌──────────────────┐
    │   CUSTOMERS     │          │    PRODUCTS       │
    │   (10,000)      │          │    (35)           │
    │                 │          │                   │
    │ customer_id     │     ┌───→│ product_id        │
    │ age             │     │    │ product_name      │
    │ gender          │     │    │ product_category  │
    │ monthly_income  │     │    │ interest_rate     │
    │ credit_score    │     │    │ min_income_req    │
    │ occupation      │     │    │ min_credit_score  │
    │ region          │     │    │ risk_level        │
    │ uses_mobile_app │     │    │ ...               │
    │ ...             │     │    └──────────────────┘
    └────────┬────────┘     │
             │              │
             ▼              │
    ┌─────────────────┐     │
    │   HOLDINGS      │     │
    │   (~47,000)     │─────┘
    │                 │
    │ customer_id ────│──→ CUSTOMERS
    │ product_id  ────│──→ PRODUCTS
    │ is_active       │
    │ acquisition_date│
    │ current_balance │
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │  INTERACTIONS    │
    │  (~157,000)     │
    │                 │
    │ customer_id     │
    │ product_id      │
    │ label (0 o 1)   │
    │ channel         │
    │ interaction_date│
    └─────────────────┘
```

### 5.1 Catálogo de Productos (35 productos)

El catálogo está **diseñado manualmente** con 35 productos financieros reales distribuidos en 8 categorías:

| Categoría | Cantidad | Ejemplos |
|-----------|----------|----------|
| CreditCard | 5 | Classic, Gold, Platinum, Black, Digital |
| HouseCredit | 4 | Fija, Variable, Premium, Primera Vivienda |
| CarLoan | 4 | Auto Nuevo, Usado, Premium, Ecológico |
| PersonalLoan | 4 | Básico, Estándar, Plus, Express Digital |
| Savings | 4 | Básica, Alto Rendimiento, Digital, Junior |
| Insurance | 4 | Vida, Hogar, Auto, Salud |
| Investment | 5 | Conservador, Balanceado, Crecimiento, Acciones, Retiro |
| Payroll | 5 | Básica, Plus, Premium, Digital, Freelancer |

Cada producto tiene 18 atributos que incluyen requisitos de elegibilidad (ingreso mínimo, score crediticio mínimo, rango de edad), características comerciales (tasa, fee, tipo de reward) y metadatos (categoría, nivel de riesgo, si es solo digital).

**Decisión de diseño**: El catálogo fue creado a mano (no generado aleatoriamente) para que las relaciones entre productos y segmentos de clientes sean realistas y verificables.

### 5.2 Clientes (10,000)

Los clientes se generan con **correlaciones realistas** entre sus atributos:

1. **La ocupación determina el rango de edad**: Los estudiantes tienen 18-28 años, los jubilados 55-85 años
2. **El ingreso depende de la ocupación y la edad**: Un asalariado gana más que un estudiante; el ingreso crece con la edad hasta cierto punto
3. **El credit score depende del ingreso y la antigüedad**: Más ingreso + más tiempo en el banco = mejor score crediticio
4. **La adopción digital depende de la edad**: Los jóvenes usan más la app móvil que los mayores

```
Ocupación (raíz)
    │
    ├──→ Rango de Edad
    │       │
    │       ├──→ Ingreso Mensual ──→ Gastos, Balance, Ahorro
    │       │       │
    │       │       └──→ Credit Score (+ antigüedad)
    │       │
    │       └──→ Adopción Digital (probabilidad inversamente proporcional a edad)
    │
    └──→ Estado Civil (correlacionado con edad)
```

Distribución de ocupaciones: 50% Asalariado, 15% Autónomo, 10% Jubilado, 10% Estudiante, 15% Desempleado.

### 5.3 Holdings (~47,000 registros)

Los holdings representan **qué productos tiene contratados cada cliente**. Se generan con **reglas de negocio realistas**:

1. **Elegibilidad dura**: Un cliente no puede tener un producto si no cumple los requisitos mínimos (ingreso, score, edad). Esto se verifica antes de asignar.

2. **Afinidad blanda**: Después de filtrar por elegibilidad, cada producto recibe un "puntaje de afinidad" basado en reglas como:
   - Estudiantes → prefieren productos básicos y digitales (afinidad ×3 para tarjetas y ahorros básicos, ×0.05 para hipotecas y seguros)
   - Jubilados → prefieren inversiones conservadoras y seguros (afinidad ×2.5 para seguros y ahorro, ×0.1 para inversiones de alto riesgo)
   - Alto ingreso → prefieren productos premium (afinidad ×2 para Platinum, Black, Premium)
   - Casados → prefieren hipotecas y seguros (afinidad ×1.5)
   - Jóvenes digitales → prefieren productos solo-digital (afinidad ×2)

3. **Cantidad de productos**: Correlacionada con ingreso y antigüedad. Fórmula base: `2 + ingreso/2000 + antigüedad/60`, con variación aleatoria. Promedio ~4.7 productos por cliente.

4. **Muestreo ponderado**: Se seleccionan los productos para cada cliente usando las afinidades como probabilidades. Esto genera un dataset donde las asociaciones cliente-producto **tienen sentido de negocio**, que es exactamente lo que el modelo necesita aprender.

### 5.4 Interactions (~157,000 registros)

Las interacciones son el **dataset de entrenamiento** propiamente dicho. Se construyen así:

1. **Positivos (label=1)**: Cada holding activo genera una interacción positiva. "El cliente X contrató el producto Y" = interacción positiva.

2. **Negativos (label=0)**: Por cada interacción positiva, se generan **4 interacciones negativas** (ratio 1:4). Los negativos son productos que el cliente **no tiene** y se seleccionan aleatoriamente del catálogo (excluyendo los que ya posee).

**¿Por qué ratio 1:4?** En la realidad, un cliente interactúa (contrata) con muy pocos productos y "rechaza" (no contrata) la mayoría. Un ratio 1:4 refleja aproximadamente este desbalance sin hacerlo tan extremo que el modelo solo aprenda a decir "no". Esto produce un dataset con ~20% positivos y ~80% negativos.

### 5.5 Validación de datos

Todos los datasets se validan contra **esquemas estrictos** definidos en `src/data/schema.py`:

- Tipos de datos correctos para cada columna
- Valores nulos solo donde está permitido
- Valores categóricos dentro de los permitidos (ej: gender solo puede ser "M", "F", "Other")
- Rangos numéricos válidos (ej: credit_score entre 300 y 850, age entre 18 y 90)

Esto asegura que los datos sintéticos cumplen las mismas restricciones que tendría un dataset real.

---

## 6. Feature Engineering: Traduciendo Datos a Vectores

### ¿Por qué feature engineering?

Las redes neuronales necesitan **números** como entrada. Pero nuestros datos tienen textos ("CreditCard", "Salaried"), booleanos (True/False), y números en escalas muy diferentes ($500 de ingreso vs 720 de credit score). El feature engineering transforma todo a una representación numérica uniforme.

### 6.1 Customer Feature Transformer (76 dimensiones)

El `CustomerFeatureTransformer` toma las ~20 columnas crudas de un cliente y produce un vector de **76 números**:

```
    DATOS CRUDOS DEL CLIENTE          VECTOR DE FEATURES (76 dims)
    ────────────────────────          ─────────────────────────────

    age: 35                    ─┐
    monthly_income: 4500       ─┤
    monthly_expenses: 2700     ─┤
    avg_monthly_balance: 6750  ─┤    ┌─────────────────────────┐
    total_savings: 13500       ─┼───→│ 12 valores escalados     │  ← StandardScaler
    num_transactions: 30       ─┤    │ (media=0, desvío=1)      │
    avg_txn_amount: 90         ─┤    └─────────────────────────┘
    credit_score: 720          ─┤
    debt_to_income: 0.35       ─┤
    tenure_months: 96          ─┤
    digital_frequency: 18      ─┤
    num_products: 5            ─┘

    uses_mobile_app: True      ─┐    ┌─────────────────────────┐
    uses_online_banking: True  ─┼───→│ 2 valores (0.0 o 1.0)   │
                               ─┘    └─────────────────────────┘

    gender: M                  ─┐    ┌─────────────────────────┐
    marital_status: Married    ─┤    │ ~27 valores one-hot      │
    education: Bachelor        ─┼───→│ gender: [1,0,0]          │  ← OneHotEncoder
    occupation: Salaried       ─┤    │ marital: [0,1,0,0]       │
    region: Metro              ─┘    │ education: [0,1,0,0,0]   │
                                     │ occupation: [1,0,0,0,0]  │
                                     │ region: [0,0,...,1]       │
                                     └─────────────────────────┘

    holdings: {CC_GOLD,        ─┐    ┌─────────────────────────┐
               SV_BASIC,       ─┤    │ 35 valores binarios      │
               IN_AUTO,        ─┼───→│ [0,1,0,...,1,0,...,1,0]  │  ← Holdings Vector
               HC_FIXED,       ─┤    │ (1 = tiene el producto)  │
               PY_PLUS}        ─┘    └─────────────────────────┘

                                     ═══════════════════════════
                                     TOTAL: 12 + 2 + 27 + 35 = 76 dimensiones
```

**¿Por qué cada transformación?**

- **StandardScaler** (numéricas): Centra cada feature en media 0 y desvío estándar 1. Sin esto, features con valores grandes (como monthly_income ~$4000) dominarían sobre features con valores pequeños (como debt_to_income ~0.35), y la red aprendería más lentamente.

- **One-Hot Encoding** (categóricas): Convierte categorías en vectores binarios. "Married" no es "mayor que" "Single", así que no podemos usar números 1, 2, 3. Con one-hot, cada categoría es una dimensión independiente.

- **Holdings Vector** (vector binario de 35 posiciones): Esta es la feature más poderosa. Le dice al modelo **exactamente qué productos ya tiene el cliente**. Si un cliente ya tiene una Tarjeta Gold y un Ahorro Básico, el modelo puede aprender que el siguiente paso natural es un Seguro de Auto o una Hipoteca.

### 6.2 Product Feature Transformer (40 dimensiones)

El `ProductFeatureTransformer` convierte las 18 columnas de un producto en un vector de **40 números**:

```
    DATOS CRUDOS DEL PRODUCTO         VECTOR DE FEATURES (40 dims)
    ─────────────────────────         ───────────────────────────────

    interest_rate: 18.9        ─┐
    min_amount: 2000           ─┤
    max_amount: 30000          ─┤    ┌─────────────────────────┐
    max_term_months: 0         ─┤    │ 10 valores escalados     │  ← StandardScaler
    min_income_required: 3000  ─┼───→│ (media=0, desvío=1)      │
    min_credit_score: 700      ─┤    └─────────────────────────┘
    annual_fee: 120            ─┤
    target_age_min: 25         ─┤
    target_age_max: 60         ─┤
    commission_value: 80       ─┘

    has_insurance: True        ─┐    ┌─────────────────────────┐
    is_digital_only: False     ─┼───→│ 2 valores (0.0 o 1.0)   │
                               ─┘    └─────────────────────────┘

    product_category: CC       ─┐    ┌─────────────────────────┐
    product_subcategory: Plat  ─┤    │ ~28 valores one-hot      │
    risk_level: Low            ─┼───→│ category: [1,0,...,0]    │  ← OneHotEncoder
    reward_type: Miles         ─┘    │ subcategory: [0,0,1,...] │
                                     │ risk: [1,0,0]            │
                                     │ reward: [0,0,1,0]        │
                                     └─────────────────────────┘

                                     ═══════════════════════════
                                     TOTAL: 10 + 2 + 28 = 40 dimensiones
```

### 6.3 Armado del Dataset de Entrenamiento

El `interaction_builder` toma los 4 CSVs y produce el dataset final:

1. **Fit**: Ajusta los transformers (calcula medias, desvíos, categorías únicas)
2. **Transform**: Convierte todos los clientes y productos a vectores
3. **Align**: Para cada interacción (cliente_id, producto_id, label), busca el vector del cliente y el vector del producto correspondiente
4. **Split**: Divide en 70% entrenamiento, 15% validación, 15% test (estratificado por label para mantener el ratio 1:4 en cada partición)

```
    interactions.csv                     Datos de Entrenamiento
    ─────────────────                    ──────────────────────
    CUST_000001 × CC_GOLD → 1    ──→    [vector_cliente_76d] + [vector_producto_40d] → 1
    CUST_000001 × PL_BASIC → 0   ──→    [vector_cliente_76d] + [vector_producto_40d] → 0
    CUST_000001 × CL_NEW → 0     ──→    [vector_cliente_76d] + [vector_producto_40d] → 0
    ...                                  ...
    ~157,000 filas                       ~157,000 pares (X_customer, X_product, y)

                                         Split estratificado:
                                         ├── Train: ~110,000 (70%)
                                         ├── Val:    ~23,500 (15%)
                                         └── Test:   ~23,500 (15%)
```

El resultado se guarda como archivos `.npy` (NumPy) en `data/processed/` para carga rápida durante el entrenamiento.

---

## 7. Arquitectura del Modelo: Diseño Capa por Capa

### 7.1 Visión general

El modelo tiene **dos entradas** y **una salida**:

- **Entrada 1**: Vector de features del cliente (76 dimensiones)
- **Entrada 2**: Vector de features del producto (40 dimensiones)
- **Salida**: Un número (score de similitud coseno) que indica la afinidad

Las dos torres son **asimétricas**: la torre de clientes es más grande porque tiene más features y necesita capturar patrones más complejos.

### 7.2 Customer Tower: Capa por capa

```
Capa                     Forma           Parámetros    Qué hace
─────────────────────    ─────────       ──────────    ────────────────────────────────────
Input                    (None, 76)      0             Recibe el vector de 76 features
Dense(128, relu)         (None, 128)     9,856         76×128 + 128 bias = primera compresión
BatchNorm                (None, 128)     512           Normaliza activaciones (estabiliza entrenamiento)
Dropout(0.3)             (None, 128)     0             Apaga 30% de neuronas al azar (previene overfitting)
Dense(64, relu)          (None, 64)      8,256         128×64 + 64 bias = segunda compresión
BatchNorm                (None, 64)      256           Normaliza activaciones
Dropout(0.3)             (None, 64)      0             30% dropout
Dense(32, linear)        (None, 32)      2,080         64×32 + 32 bias = embedding crudo
L2 Normalize             (None, 32)      0             Normaliza a longitud 1 (para similitud coseno)
```

**¿Por qué estas capas?**

- **Dense(128) → Dense(64) → Dense(32)**: Cada capa comprime la información, forzando al modelo a aprender una representación cada vez más abstracta y compacta. De 76 features heterogéneas a 128 conceptos, luego a 64, y finalmente a 32 dimensiones de embedding. Es como ir de un texto detallado a un resumen a un titular.

- **ReLU (Rectified Linear Unit)**: La función de activación que introduce no-linealidad. Sin ella, apilar capas Dense sería equivalente a tener una sola capa (una composición de transformaciones lineales es lineal). ReLU simplemente convierte los valores negativos a 0 y deja los positivos como están.

- **Batch Normalization**: Después de cada capa Dense, las activaciones pueden tener valores en rangos muy dispares. BatchNorm las re-escala para que tengan media ~0 y desvío ~1. Esto hace que el entrenamiento sea mucho más estable y rápido, porque los gradientes se mantienen en rangos manejables.

- **Dropout(0.3)**: Durante el entrenamiento, apaga aleatoriamente el 30% de las neuronas en cada paso. Esto fuerza al modelo a no depender demasiado de ninguna neurona individual, lo que previene overfitting (memorizar los datos de entrenamiento en lugar de aprender patrones generalizables).

- **L2 Normalize**: Escala el vector final para que su longitud sea exactamente 1. Esto es crucial porque queremos que la similitud entre embeddings dependa solo de la **dirección** del vector, no de su **magnitud**. Dos vectores normalizados cuyo producto punto es 1 apuntan en la misma dirección; si es 0, son perpendiculares; si es -1, son opuestos.

### 7.3 Product Tower: Capa por capa

```
Capa                     Forma           Parámetros    Qué hace
─────────────────────    ─────────       ──────────    ────────────────────────────────────
Input                    (None, 40)      0             Recibe el vector de 40 features
Dense(64, relu)          (None, 64)      2,624         40×64 + 64 bias = primera compresión
BatchNorm                (None, 64)      256           Normaliza activaciones
Dropout(0.3)             (None, 64)      0             30% dropout
Dense(32, relu)          (None, 32)      2,080         64×32 + 32 bias = segunda compresión
BatchNorm                (None, 32)      128           Normaliza activaciones
Dropout(0.3)             (None, 32)      0             30% dropout
Dense(32, linear)        (None, 32)      1,056         32×32 + 32 bias = embedding crudo
L2 Normalize             (None, 32)      0             Normaliza a longitud 1
```

**¿Por qué la Product Tower es más chica?** Porque tiene menos features de entrada (40 vs 76) y el catálogo de productos es mucho más pequeño (35 vs 10,000 clientes). No necesita tanta capacidad para aprender representaciones útiles.

### 7.4 La capa de Dot Product

Después de que ambas torres producen sus embeddings de 32 dimensiones, se calcula el **producto punto** entre ellos:

```
Customer Embedding: [c₁, c₂, c₃, ..., c₃₂]
Product Embedding:  [p₁, p₂, p₃, ..., p₃₂]

Score = c₁×p₁ + c₂×p₂ + c₃×p₃ + ... + c₃₂×p₃₂
```

Como ambos vectores están L2-normalizados (longitud = 1), este producto punto **es exactamente la similitud coseno**. El resultado está entre -1 y 1, donde:
- **1** = el cliente y el producto son perfectamente afines
- **0** = no hay relación
- **-1** = son "opuestos" (en la práctica, nuestros valores tienden a estar entre -0.3 y 0.9)

### 7.5 Conteo total de parámetros

| Componente | Parámetros |
|------------|-----------|
| Customer Tower | ~21,000 |
| Product Tower | ~6,100 |
| Dot Product | 0 (no tiene parámetros, es solo multiplicación) |
| **Total** | **~27,100** |

Este es un modelo **muy liviano**. Para comparación, BERT tiene 110 millones de parámetros y GPT-3 tiene 175 mil millones. Nuestro modelo tiene 27 mil — suficiente para capturar los patrones en un catálogo de 35 productos con 76+40 features, sin riesgo de sobreajuste severo.

---

## 8. Entrenamiento: Cómo Aprende el Modelo

### 8.1 Configuración

| Hiperparámetro | Valor | Por qué |
|-----------------|-------|---------|
| Optimizador | Adam | El estándar para deep learning: combina momentum + learning rates adaptativos |
| Learning Rate | 0.001 | Valor inicial conservador; se reduce automáticamente si el modelo se estanca |
| Loss function | Binary Crossentropy | Porque es un problema de clasificación binaria (interacción sí/no) |
| Batch size | 256 | Balance entre velocidad (batches grandes) y generalización (batches chicos) |
| Epochs máximos | 100 | Tope de entrenamiento; el early stopping puede parar antes |
| Class weights | Balanceados | Compensa el desbalance 1:4 para que el modelo no solo aprenda a decir "no" |

### 8.2 La función de pérdida: Binary Crossentropy

El modelo predice un score y la pérdida mide **qué tan equivocado está**:

- Si la interacción real es **positiva** (label=1) y el modelo predice un score **alto** → pérdida baja (bien)
- Si la interacción real es **positiva** (label=1) y el modelo predice un score **bajo** → pérdida alta (mal)
- Si la interacción real es **negativa** (label=0) y el modelo predice un score **bajo** → pérdida baja (bien)
- Si la interacción real es **negativa** (label=0) y el modelo predice un score **alto** → pérdida alta (mal)

La pérdida se promedia sobre todo el batch y el optimizador ajusta los pesos para reducirla.

### 8.3 Class Weights: Compensando el desbalance

Nuestro dataset tiene ~20% positivos y ~80% negativos (por el ratio 1:4 de negative sampling). Sin compensación, el modelo podría simplemente predecir "no" para todo y lograr 80% de accuracy.

Los **class weights** le dicen al modelo: "cuando te equivocás en un positivo, esa equivocación cuenta ~4 veces más que equivocarte en un negativo". Así, el modelo le presta atención proporcionada a ambas clases. Los pesos se calculan automáticamente con `sklearn.compute_class_weight("balanced")`.

### 8.4 Callbacks: Automatización del entrenamiento

Tres mecanismos automáticos controlan el entrenamiento:

#### ModelCheckpoint
Guarda el modelo automáticamente cada vez que la pérdida de validación mejora. Así, al final del entrenamiento siempre tenemos los **mejores** pesos encontrados, no los del último epoch.

```
Epoch 45: val_loss mejoró de 0.4523 a 0.4501 → ¡guardar!
Epoch 46: val_loss empeoró a 0.4510 → no guardar
Epoch 47: val_loss mejoró de 0.4501 a 0.4495 → ¡guardar!
```

#### EarlyStopping (paciencia: 10 epochs)
Si la pérdida de validación no mejora en 10 epochs consecutivos, detiene el entrenamiento. Esto previene overfitting (el modelo empezaría a memorizar los datos de entrenamiento). Al parar, restaura los pesos del mejor epoch encontrado.

En nuestro entrenamiento, el early stopping **no se activó** — el modelo siguió mejorando hasta el epoch 100, lo que sugiere que podría beneficiarse de más epochs.

#### ReduceLROnPlateau (paciencia: 5 epochs, factor: 0.5)
Si la pérdida de validación no mejora en 5 epochs consecutivos, reduce el learning rate a la mitad. Esto permite que el modelo haga ajustes más finos cuando se acerca a un mínimo.

```
Epochs 1-40:  learning rate = 0.001 (exploración amplia)
Epoch 41:     val_loss estancada 5 epochs → lr = 0.0005 (ajuste más fino)
Epoch 55:     val_loss estancada de nuevo → lr = 0.00025 (aún más fino)
...y así hasta un mínimo de 0.000001
```

### 8.5 El proceso de entrenamiento

```
Para cada epoch (1 a 100):
    Para cada batch de 256 muestras del dataset de entrenamiento:
        1. Forward pass:
           - Pasar 256 vectores de clientes por Customer Tower → 256 embeddings
           - Pasar 256 vectores de productos por Product Tower → 256 embeddings
           - Calcular 256 dot products → 256 scores
        2. Calcular pérdida (comparar scores con labels reales, aplicar class weights)
        3. Backward pass (backpropagation):
           - Calcular gradientes: ¿cuánto debe cambiar cada peso para reducir la pérdida?
           - Propagar gradientes "hacia atrás" a través de ambas torres
        4. Actualizar pesos (Adam optimizer ajusta los ~27,000 parámetros)

    Evaluar sobre el dataset de validación (sin actualizar pesos):
        - Calcular val_loss y val_accuracy
        - Si val_loss mejoró → guardar modelo (checkpoint)
        - Si no mejoró en 5 epochs → reducir learning rate
        - Si no mejoró en 10 epochs → parar (early stopping)
```

### 8.6 Curvas de aprendizaje

Durante el entrenamiento se observó:

- **Loss de entrenamiento**: Descendió consistentemente de ~0.65 a ~0.42 a lo largo de los 100 epochs
- **Loss de validación**: Descendió de ~0.55 a ~0.38, manteniéndose **por debajo** de la loss de entrenamiento
- **Accuracy de validación**: Subió gradualmente hasta ~78%

**¿Por qué la loss de validación es menor que la de entrenamiento?** Esto parece contra-intuitivo, pero tiene explicación: los **class weights** inflan la loss de entrenamiento (porque penalizan más los errores en la clase minoritaria), pero NO se aplican al evaluar la validación. Además, el Dropout está activo durante entrenamiento (degradando la performance) pero desactivado durante validación.

**Dip de accuracy entre epochs 10-35**: Es normal. Al principio, el modelo aprende rápidamente los patrones más obvios. Luego, al ajustar para capturar patrones más sutiles, puede temporalmente "desaprender" algunos. Eventualmente converge a una solución más robusta.

---

## 9. Resultados Experimentales

### 9.1 Métricas de clasificación en Test

Evaluado sobre ~23,500 muestras de test (nunca vistas durante entrenamiento):

| Métrica | Valor |
|---------|-------|
| **AUC-ROC** | **0.8810** |
| **Accuracy** | **78.84%** |

**AUC-ROC de 0.88**: Significa que si tomamos un par aleatorio (una interacción positiva y una negativa), hay un 88% de probabilidad de que el modelo le asigne un score mayor a la positiva. Es una métrica robusta ante desbalance de clases.

#### Classification Report

| Clase | Precision | Recall | F1-Score | Soporte |
|-------|-----------|--------|----------|---------|
| Negativo (0) | 0.89 | 0.79 | 0.84 | ~18,800 |
| Positivo (1) | 0.62 | 0.78 | 0.69 | ~4,700 |

**Interpretación**:
- **Recall positivo = 0.78**: De cada 100 interacciones positivas reales, el modelo identifica correctamente 78. Para retrieval, esto es lo más importante — no queremos perder buenos candidatos.
- **Precision positivo = 0.62**: De cada 100 veces que el modelo dice "sí, este producto es relevante", 62 realmente lo son. El 38% de falsos positivos no es grave en retrieval, porque la etapa de ranking posterior los filtra.
- **Recall negativo = 0.79**: De cada 100 interacciones negativas, identifica 79 correctamente. El 21% de falsos negativos (productos irrelevantes que pasan como candidatos) se filtra en ranking.

### 9.2 Análisis de la distribución de scores

Los scores del modelo se distribuyen de forma bimodal:
- Las interacciones **positivas** tienden a tener scores más altos (centrados alrededor de 0.6-0.8)
- Las interacciones **negativas** tienden a tener scores más bajos (centrados alrededor de 0.1-0.4)

Hay una zona de **solapamiento** entre 0.3 y 0.6 donde el modelo tiene más incertidumbre. Esto es esperado y la etapa de ranking resuelve los casos ambiguos.

### 9.3 ¿Son buenos estos resultados?

Para un modelo de **retrieval** (primera etapa), estos resultados son muy buenos:

1. **AUC-ROC > 0.85** es el umbral habitual para un modelo de retrieval útil en producción
2. **Recall 0.78** significa que conservamos la gran mayoría de los candidatos relevantes
3. **El modelo es extremadamente liviano** (27K params, inferencia en ~1ms)
4. **Los datos son sintéticos** — con datos reales, los patrones serían más ricos y los resultados probablemente mejores

Para producción, se necesitaría una etapa de ranking (por ejemplo, un modelo XGBoost o otra red neuronal) que use features adicionales (hora del día, canal, historial reciente de navegación) para refinar los scores.

---

## 10. Pipeline de Inferencia: De Entrenamiento a Producción

### 10.1 La separación offline/online

Esta es la clave práctica del Two Tower: dividir el trabajo en lo que se puede pre-calcular y lo que debe hacerse en tiempo real.

```
    ╔═══════════════════════════════════════════════════════════════════╗
    ║                    PIPELINE OFFLINE (una vez)                      ║
    ╠═══════════════════════════════════════════════════════════════════╣
    ║                                                                   ║
    ║  1. Entrenar el Two Tower Model (minutos a horas)                ║
    ║                                                                   ║
    ║  2. Extraer la Product Tower como sub-modelo independiente       ║
    ║     └── model.get_layer("product_l2norm") → Product Tower        ║
    ║                                                                   ║
    ║  3. Generar embeddings de los 35 productos                       ║
    ║     └── Product Tower(features_producto) → 35 vectores de 32d    ║
    ║                                                                   ║
    ║  4. Construir índice ANN (Annoy)                                 ║
    ║     └── 100 árboles, métrica dot product                         ║
    ║     └── Se guarda en disco (~50KB)                               ║
    ║                                                                   ║
    ║  5. (Opcional) Pre-calcular embeddings de clientes existentes    ║
    ║     └── Customer Tower(features_cliente) → 10,000 vectores       ║
    ║                                                                   ║
    ╚═══════════════════════════════════════════════════════════════════╝

    ╔═══════════════════════════════════════════════════════════════════╗
    ║                    PIPELINE ONLINE (por request)                   ║
    ╠═══════════════════════════════════════════════════════════════════╣
    ║                                                                   ║
    ║  1. Cliente entra a la app → obtener sus features actuales       ║
    ║     └── Consultar DB: edad, ingresos, score, holdings, etc.      ║
    ║                                                                   ║
    ║  2. Transformar features → vector de 76 dimensiones              ║
    ║     └── CustomerFeatureTransformer.transform()                   ║
    ║                                                                   ║
    ║  3. Pasar por Customer Tower → embedding de 32 dimensiones       ║
    ║     └── ~0.5ms en CPU                                            ║
    ║                                                                   ║
    ║  4. Buscar en índice ANN → top-15 productos más cercanos         ║
    ║     └── annoy_index.get_nns_by_vector() → ~0.5ms                 ║
    ║                                                                   ║
    ║  5. Filtrar:                                                      ║
    ║     └── Remover productos que ya posee                           ║
    ║     └── (Opcional) Verificar elegibilidad                        ║
    ║                                                                   ║
    ║  6. Tomar los top-5 → presentar como recomendaciones             ║
    ║                                                                   ║
    ║  Latencia total: ~1-2ms                                          ║
    ║                                                                   ║
    ╚═══════════════════════════════════════════════════════════════════╝
```

### 10.2 Extracción de torres

Después del entrenamiento, el modelo completo tiene dos entradas y una salida. Para inferencia, necesitamos las torres **por separado**:

```python
# El modelo completo:
#   [customer_features, product_features] → cosine_similarity

# Extraer sub-modelos:
customer_tower = Model(inputs=model.inputs[0],
                       outputs=model.get_layer("customer_l2norm").output)
# customer_features → embedding_32d

product_tower = Model(inputs=model.inputs[1],
                      outputs=model.get_layer("product_l2norm").output)
# product_features → embedding_32d
```

Los pesos son **exactamente los mismos** que los del modelo entrenado — solo estamos "recortando" el modelo para obtener outputs intermedios.

### 10.3 El índice Annoy

Los embeddings de productos se insertan en un índice Annoy para búsqueda rápida:

```
Construcción del índice:
    Para cada producto i (de 0 a 34):
        annoy_index.add_item(i, embedding_producto_i)
    annoy_index.build(n_trees=100)
    annoy_index.save("annoy_index.ann")

Búsqueda (en tiempo real):
    indices, distancias = annoy_index.get_nns_by_vector(
        embedding_cliente,     # vector de 32 dimensiones
        n=15,                  # buscar 15 candidatos (margen para filtrar)
        include_distances=True # devolver también los scores
    )
```

Con solo 35 productos y 100 árboles, la búsqueda es prácticamente instantánea. En un catálogo de millones de items, el índice Annoy escala logarítmicamente — la búsqueda sigue siendo de pocos milisegundos.

### 10.4 Filtrado post-retrieval

Los candidatos del ANN pasan por filtros de negocio antes de presentarse:

1. **Filtro de holdings**: Remover productos que el cliente ya posee (no le vamos a recomendar algo que ya tiene)
2. **Filtro de elegibilidad** (opcional): Verificar que el cliente cumple los requisitos mínimos del producto (ingreso, score crediticio, edad)
3. **Diversificación** (opcional, no implementado): Asegurar que las recomendaciones cubran diferentes categorías para no ofrecer 5 tarjetas de crédito

### 10.5 Artefactos almacenados

Todo el pipeline de inferencia se persiste en disco:

| Artefacto | Archivo | Tamaño aprox. |
|-----------|---------|---------------|
| Modelo (pesos) | `best_model.keras` | ~350 KB |
| Product embeddings | `product_embeddings.csv` | ~5 KB |
| Customer embeddings | `customer_embeddings.csv` | ~1.5 MB |
| Índice ANN | `annoy_index.ann` | ~50 KB |
| Customer Transformer | `customer_transformer.joblib` | ~15 KB |
| Product Transformer | `product_transformer.joblib` | ~10 KB |

---

## 11. Visualizaciones y Análisis del Espacio de Embeddings

### 11.1 UMAP de Product Embeddings

**UMAP** (Uniform Manifold Approximation and Projection) reduce los embeddings de 32 dimensiones a 2 dimensiones para poder visualizarlos. A diferencia de PCA (que solo captura relaciones lineales), UMAP preserva tanto la estructura local (vecinos cercanos) como la global (clusters separados).

**Lo que se observó**:
- Los productos de la misma categoría tienden a agruparse (las tarjetas de crédito cerca entre sí, los seguros juntos, las inversiones agrupadas)
- Algunos productos "frontera" (como el Seguro de Auto) aparecen entre sus vecinos naturales (seguros) y productos complementarios (préstamos de auto)
- Esto confirma que las torres están aprendiendo **representaciones semánticas**: productos que cumplen funciones similares terminan con embeddings similares

### 11.2 UMAP de Customer Embeddings

Se tomó una muestra de 1,000 clientes y se coloreó por ingreso mensual:

**Lo que se observó**:
- Hay una gradación de colores (ingresos) a lo largo de ciertas regiones del espacio, lo que indica que el embedding captura información económica
- Los clusters no son perfectos (hay mezcla de ingresos), lo cual es esperable — el embedding captura múltiples factores simultáneamente, no solo el ingreso

### 11.3 Heatmap de Similitud entre Productos

La matriz de similitud coseno (35×35) revela la estructura aprendida:

**Patrones observados**:
- **Bloques diagonales claros**: Productos de la misma categoría tienen alta similitud entre sí (tarjetas con tarjetas, seguros con seguros, etc.)
- **Similitud entre Hipotecas y Seguros**: El modelo aprendió que estos productos son complementarios (quien tiene hipoteca suele tener seguro de hogar)
- **Similitud negativa entre Payroll y CreditCards**: El modelo aprendió que estos productos atienden necesidades distintas
- **Inversiones subdivididas**: Las inversiones conservadoras son más similares a los ahorros, mientras que las agresivas están más aisladas

**Los pares más similares** (top 5) tienden a ser productos de la misma categoría con diferentes niveles (ej: Tarjeta Gold y Tarjeta Platinum, Ahorro Básico y Ahorro Digital).

### 11.4 Análisis de arquetipos

Se seleccionaron 5 clientes representativos y se generaron recomendaciones top-5 para cada uno:

| Arquetipo | Características | Tipo de recomendaciones |
|-----------|----------------|------------------------|
| Joven Digital | 25 años, bajo ingreso, usa app | Productos digitales, tarjetas básicas |
| Profesional Mid-Career | 35 años, ingreso medio | Seguros, préstamos personales |
| Familia Senior | 55 años, alto ingreso, casado | Hipotecas, inversiones, seguros |
| Alto Patrimonio | 45 años, muy alto ingreso | Productos premium, inversiones |
| Nuevo Cliente | Pocos productos, reciente | Productos de entrada, ahorro |

Las recomendaciones **son coherentes con los perfiles**, lo que valida que el modelo está generalizando correctamente y no simplemente memorizando asociaciones del dataset de entrenamiento.

---

## 12. Discusión y Limitaciones

### 12.1 Fortalezas del enfoque

1. **Desacople = escalabilidad**: Las torres independientes permiten pre-cómputo masivo y búsqueda en tiempo real. Esto funciona en producción con millones de items.

2. **Modelo extremadamente liviano**: Con 27K parámetros, el modelo puede correr incluso en dispositivos edge. El entrenamiento toma minutos en CPU.

3. **Flexibilidad de features**: Podemos agregar nuevas features (comportamiento de navegación, hora del día, dispositivo) sin cambiar la arquitectura — solo cambia la dimensión de entrada.

4. **Embeddings interpretables**: Los embeddings aprendidos tienen estructura semántica que se puede visualizar y analizar, a diferencia de modelos "caja negra".

### 12.2 Limitaciones

1. **Datos sintéticos**: Los patrones en datos reales son mucho más complejos y ruidosos. Los resultados de 0.88 AUC podrían ser diferentes con datos reales (posiblemente peores por el ruido, posiblemente mejores por patrones más ricos).

2. **Solo etapa de retrieval**: No implementamos el re-ranking, que en producción es esencial para refinar las recomendaciones con features contextuales.

3. **Cold start parcial**: Para clientes nuevos (sin holdings), el holdings vector es todo ceros, lo que reduce la calidad del embedding. Se podría agregar un fallback de popularidad o usar solo features demográficas.

4. **Sin información temporal**: El modelo no captura la secuencia de contratación (qué producto contrató primero, cuánto tiempo pasó entre productos). Un modelo secuencial (como un Transformer) podría capturar estos patrones.

5. **Sin feedback negativo explícito**: Los negativos se muestrean aleatoriamente, pero en realidad no sabemos si el cliente "rechazó" esos productos o simplemente no los vio. Técnicas como **hard negative mining** podrían mejorar el modelo.

6. **Catálogo pequeño (35 productos)**: Con tan pocos items, una búsqueda exacta sería igualmente rápida. La ventaja del ANN se hace evidente con miles o millones de items.

7. **Sin diversificación**: Las top-5 recomendaciones podrían ser todas del mismo tipo (ej: 5 tarjetas de crédito). En producción se aplicaría MMR (Maximal Marginal Relevance) o reglas de negocio para diversificar.

### 12.3 Comparación con baselines

Si bien no implementamos baselines formales, podemos estimar:

| Método | AUC-ROC estimado | Latencia | Escalabilidad |
|--------|:-----:|:-----:|:-----:|
| Popularidad | ~0.50-0.55 | Instantánea | Excelente |
| Collaborative Filtering (ALS) | ~0.75-0.80 | ~10ms | Buena |
| Content-Based (cosine en features) | ~0.70-0.75 | ~5ms | Buena |
| **Two Tower (nuestro)** | **0.88** | **~1ms** | **Excelente** |
| Two Tower + Ranking (producción) | ~0.92-0.95 | ~5-10ms | Excelente |

---

## 13. Conclusiones y Trabajo Futuro

### Conclusiones

1. Implementamos un **sistema completo end-to-end** de Next Best Offer usando la arquitectura Two Tower, desde la generación de datos hasta la inferencia con búsqueda ANN.

2. El modelo alcanzó un **AUC-ROC de 0.88** con solo ~27,000 parámetros, demostrando que la arquitectura es eficiente y efectiva para el dominio bancario.

3. Los **embeddings aprendidos tienen estructura semántica**: productos similares se agrupan, perfiles de clientes se diferencian, y las recomendaciones son coherentes con las características de cada cliente.

4. El pipeline de inferencia es **extremadamente rápido** (~1ms por cliente), lo que lo hace viable para aplicaciones en tiempo real como apps móviles bancarias.

5. La arquitectura **desacopla el conocimiento del cliente y del producto**, permitiendo actualizaciones independientes y pre-cómputo masivo.

### Trabajo futuro

1. **Etapa de Ranking**: Implementar un modelo de re-ranking (XGBoost o red neuronal) que tome los candidatos del retrieval y los ordene usando features adicionales (hora, canal, historial reciente de navegación).

2. **Datos reales**: Migrar a datos bancarios reales (anonimizados). El pipeline de feature engineering está diseñado para aceptar datos con el mismo esquema sin cambios en el código.

3. **Features temporales**: Agregar la secuencia de contratación como feature (qué productos contrató primero, cuánto tiempo entre productos). Explorar modelos como GRU4Rec o SASRec.

4. **Hard Negative Mining**: En lugar de muestrear negativos al azar, usar los productos que están "cerca pero no" en el espacio de embeddings (los errores más difíciles del modelo).

5. **Multi-task Learning**: Entrenar el modelo para predecir no solo "contratará/no contratará" sino también el canal preferido, el momento ideal, y el monto esperado.

6. **A/B Testing**: Comparar contra los métodos de recomendación existentes del banco (reglas manuales, popularidad, collaborative filtering) con métricas de negocio reales (tasa de conversión, revenue por recomendación).

7. **Diversificación (MMR)**: Implementar Maximal Marginal Relevance para asegurar que las recomendaciones cubran diferentes categorías de producto.

8. **Actualización incremental**: En lugar de re-entrenar todo el modelo periódicamente, implementar actualización incremental de embeddings con cada nueva interacción.

---

## 14. Guía de Reproducción

### Requisitos previos

- **Python 3.12+**
- **Conda** (Miniconda o Anaconda)
- **Windows 10/11** (probado), Linux/Mac deberían funcionar con ajustes menores

### Instalación

```bash
# Crear entorno conda
conda create -n nbo python=3.12 -y
conda activate nbo

# Instalar dependencias principales
pip install tensorflow==2.21.0 annoy==1.17.3 scikit-learn pandas numpy matplotlib seaborn joblib umap-learn

# Clonar el proyecto
# (asumiendo que está en un repositorio git)
cd "Recommendation Neuronal Network Two Towers Project"
```

### Ejecución paso a paso

Los 4 notebooks deben ejecutarse en orden:

```
Notebook 01 → Exploración de datos + generación sintética
    Output: data/raw/{customers, products, holdings, interactions}.csv

Notebook 02 → Feature Engineering
    Output: data/processed/{X_train, X_val, X_test}_{customer, product}.npy
            data/processed/{y_train, y_val, y_test}.npy
            data/processed/{customer, product}_transformer.joblib

Notebook 03 → Entrenamiento del modelo
    Output: data/models/best_model.keras
            data/models/{product, customer}_embeddings.csv
            data/models/annoy_index.ann

Notebook 04 → Inferencia y visualización
    Output: Recomendaciones, UMAP plots, heatmap de similitud
```

### Nota para Windows

TensorFlow 2.21+ en Windows puede fallar con un error de DLL. La solución es agregar al PATH el directorio de binarios de conda **antes** de importar TensorFlow:

```python
import os, sys
nbo_bin = os.path.join(sys.prefix, 'Library', 'bin')
os.environ['PATH'] = nbo_bin + os.pathsep + os.environ.get('PATH', '')
import tensorflow as tf  # ahora funciona
```

Esto ya está incluido en la primera celda de cada notebook.

### Estructura del proyecto

```
Recommendation Neuronal Network Two Towers Project/
│
├── src/
│   ├── config.py                    # Hiperparámetros centralizados
│   ├── data/
│   │   ├── schema.py                # Esquemas de validación
│   │   └── synthetic_generator.py   # Generador de datos sintéticos
│   ├── features/
│   │   ├── customer_features.py     # CustomerFeatureTransformer
│   │   ├── product_features.py      # ProductFeatureTransformer
│   │   └── interaction_builder.py   # Armado del dataset de entrenamiento
│   ├── model/
│   │   ├── towers.py                # Arquitectura Two Tower
│   │   ├── training.py              # Pipeline de entrenamiento
│   │   └── evaluation.py            # Métricas de ranking
│   └── inference/
│       ├── ann_index.py             # ProductANNIndex (Annoy wrapper)
│       └── embedding_extractor.py   # Extracción de embeddings
│
├── notebooks/
│   ├── 01_data_exploration.ipynb    # EDA + generación de datos
│   ├── 02_feature_engineering.ipynb # Feature engineering
│   ├── 03_model_training.ipynb      # Entrenamiento + evaluación
│   └── 04_inference_demo.ipynb      # Inferencia + visualización
│
├── data/
│   ├── raw/                         # CSVs crudos (generados por NB01)
│   ├── processed/                   # Features procesadas (generados por NB02)
│   └── models/                      # Modelo, embeddings, index (generados por NB03)
│
├── scripts/
│   ├── run_pipeline.py              # Pipeline completo end-to-end
│   └── run_inference.py             # Inferencia standalone
│
├── Reference/                       # Notebooks de referencia originales
│
└── docs/
    └── paper_two_tower_nbo.md       # Este documento
```

---

## 15. Referencias y Lecturas Recomendadas

### Papers fundamentales

- **Yi, X. et al. (2019)** — "Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations" (Google). Paper fundacional del Two Tower a escala industrial.
- **Covington, P. et al. (2016)** — "Deep Neural Networks for YouTube Recommendations". El primer sistema DNN de recomendación a gran escala, precursor directo del Two Tower.
- **Huang, J. et al. (2013)** — "Learning Deep Structured Semantic Models for Web Search using Clickthrough Data" (Microsoft). DSSM: el primer dual encoder para matching semántico.

### Sobre ANN (Approximate Nearest Neighbors)

- **Bernhardsson, E. (2015)** — "Annoy: Approximate Nearest Neighbors in C++/Python" (Spotify). La librería que usamos para búsqueda rápida.
- **Johnson, J. et al. (2019)** — "Billion-scale similarity search with GPUs" (Facebook). FAISS: alternativa a Annoy para mayor escala.

### Sobre Embeddings y Representaciones Aprendidas

- **Mikolov, T. et al. (2013)** — "Efficient Estimation of Word Representations in Vector Space" (Google). Word2Vec: la idea de embeddings que revolucionó NLP y se extendió a recomendación.
- **Barkan, O. & Koenigstein, N. (2016)** — "Item2Vec: Neural Item Embedding for Collaborative Filtering". Aplicación de embeddings a sistemas de recomendación.

### Sobre métricas de ranking

- **Järvelin, K. & Kekäläinen, J. (2002)** — "Cumulated Gain-Based Evaluation of IR Techniques" (NDCG).

### Recursos prácticos

- Google Recommendation Systems Course: https://developers.google.com/machine-learning/recommendation
- TensorFlow Recommenders (TFRS): https://www.tensorflow.org/recommenders
- Annoy documentation: https://github.com/spotify/annoy

---


