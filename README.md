# SECOP I – Caquetá Data Cleaning & Feature Engineering

This project focuses on cleaning, exploring and transforming public procurement data from Colombia’s **SECOP I** platform for the department of **Caquetá**.  
Using Python and Jupyter Notebook, the raw CSV is converted into a **model-ready “vista minable”** with standardized contract information, numeric features and encoded categorical variables suitable for downstream analytics and machine learning.

---

## Dataset

- **Source:** SECOP I – public procurement processes  
- **Scope:** Department of Caquetá (Colombia)  
- **Rows:** ~5,500  
- **Columns:** 70+  
- **File used:**  
  `VISTA_Información_de_los_procesos_de_compra_pública_registrados_en_la_plataforma_SECOP_I,_del_Departamento_del_Caquetá._20251116.csv`

Columns include information such as:

- Contract year and load year (`Anno Cargue SECOP`, `Anno Firma del Contrato`)
- Entity type and name
- Process type and status (`Tipo de Proceso`, `Estado del Proceso`)
- Contract type (`Tipo de Contrato`)
- Municipalities of execution
- Monetary amounts (contract value, additions, rubros)
- Origin of resources, post-conflict flags and peace agreement markers

---

## Objectives

1. **Diagnose data quality** (nulls, cardinality, types) for key SECOP I fields.
2. **Clean and standardize** textual and categorical values, including “No Definido”, “Sn Definir”, “N/D”, etc.
3. **Convert and normalize** monetary amounts, dates and durations into consistent numeric formats.
4. **Encode categorical variables** to build a “vista minable” ready for correlation analysis and modeling.
5. **Export** a clean, enriched CSV for future analytical work on contract types, modalities and amounts.

---

## Tech Stack

- **Language:** Python (Jupyter Notebook)
- **Libraries:**
  - `pandas`, `numpy`
  - `matplotlib`, `seaborn`
  - `scikit-learn` (`MinMaxScaler`, `KBinsDiscretizer`)
- **Environment:** Jupyter Notebook / IPython

---

## Pipeline Overview

### 1. Load and Initial Exploration

- Load the SECOP I CSV using `pandas.read_csv` with the appropriate encoding (`latin1`) and delimiter.
- Inspect:
  - Shape of the dataset (`df.shape`)
  - Data types per column
  - Sample rows (`df.head`)
  - Descriptive statistics for numeric columns (`df.describe`)

### 2. Data Quality Diagnosis

- Compute:
  - Percentage of missing values per column
  - Cardinality (number of distinct values)
- Build a **diagnostic table** with:
  - `tipo_dato` (original dtype)
  - `porc_nulos` (percentage of nulls)
  - `cardinalidad` (distinct values)
- Print sample values for key columns, including:
  - `Tipo de Proceso`, `Estado del Proceso`, `Tipo de Contrato`
  - `Municipios Ejecucion`
  - `Cuantia Proceso`, `Cuantia Contrato`, `Valor Contrato con Adiciones`
  - `Origen de los Recursos`, `EsPostConflicto`, `Pilar Acuerdo Paz`, `Punto Acuerdo Paz`

### 3. Text Cleaning and Standardization

- Strip leading/trailing spaces in all text (`object`) columns.
- Define a set of “missing strings”:
  - `"No Definido"`, `"Sn Definir"`, `"N/D"`, `"ND"`, `"Sin Adjudicar"`, `"No"`, empty strings, etc.
- Map these values to `NaN` for selected columns, such as:
  - `Estado del Proceso`
  - `Causal de Otras Formas de Contratacion Directa`
  - `Municipio Obtencion`, `Municipio Entrega`, `Municipios Ejecucion`
  - `Municipio Entidad`, `Departamento Entidad`
  - `Origen de los Recursos`, `Moneda`
  - `Pilar Acuerdo Paz`, `Punto Acuerdo Paz`
  - `EsPostConflicto`, `Marcacion Adiciones`, `Nombre Rubro`

### 4. Numeric and Date Conversion

- Monetary columns:
  - `Cuantia Proceso`, `Cuantia Contrato`
  - `Valor Total de Adiciones`, `Valor Contrato con Adiciones`, `Valor Rubro`
- Conversion steps:
  - Remove non-numeric characters (`$`, commas, spaces).
  - Cast to numeric and store in new columns:
    - `Cuantia Proceso (num)`
    - `Cuantia Contrato (num)`
    - `Valor Total de Adiciones (num)`
    - `Valor Contrato con Adiciones (num)`
    - `Valor Rubro (num)`
- Convert year and time columns to numeric:
  - `Anno Cargue SECOP`, `Anno Firma del Contrato`
  - `Plazo de Ejec del Contrato`, `Tiempo Adiciones en Dias`, `Tiempo Adiciones en Meses`
- Convert date fields to `datetime`:
  - `Fecha de Cargue en el SECOP`
  - `Fecha de Firma del Contrato`
  - `Fecha Ini Ejec Contrato`
  - `Fecha Fin Ejec Contrato`
  - `Ultima Actualizacion`
  - `Fecha Liquidacion`
- Compute **real contract duration in days**:
  - `duracion_real_dias = Fecha Fin Ejec Contrato - Fecha Ini Ejec Contrato`

### 5. Exploratory Visualizations

- Bar plots for the most frequent categories:
  - `Tipo de Proceso`
  - `Estado del Proceso`
  - `Tipo de Contrato`
  - `Origen de los Recursos`
  - `Municipios Ejecucion` (top categories)
- Histograms (linear and log scale) for:
  - `Cuantia Proceso (num)`
  - `Cuantia Contrato (num)`
  - `Valor Contrato con Adiciones (num)`
  - `Valor Rubro (num)`

### 6. Correlation Analysis

- Build a numerical subset including:
  - Years, execution times, additions and durations
  - Monetary numeric columns
  - `duracion_real_dias`
- Compute and visualize a **correlation matrix** using a heatmap.

### 7. Categorical Encoding and Vista Minable

- Apply **one-hot encoding** (`pd.get_dummies`) to selected categorical columns:
  - `Tipo de Proceso`
  - `Estado del Proceso`
  - `Tipo de Contrato`
  - `Origen de los Recursos`
  - `EsPostConflicto`
  - `Pilar Acuerdo Paz`
  - `Punto Acuerdo Paz`
- Concatenate numeric and encoded variables into a single **minable dataframe**:
  - `df_minable`
- Build a correlation subset to analyze:
  - `Cuantia Contrato (num)` vs. contract types and process types.

### 8. Normalization and Discretization

- Normalize `Cuantia Contrato (num)` with **MinMaxScaler**:
  - New column: `Cuantia Contrato (norm)`
- Discretize `Cuantia Contrato (num)` into 4 quantile-based bins with **KBinsDiscretizer**:
  - New column: `Cuantia Contrato (bin)`
- Visualize the distribution of the original and normalized amounts.

### 9. Final Minable View and Export

- Select the final set of columns for the **vista minable**, including:
  - Years, execution time and duration
  - Numeric and normalized amounts
  - Discretized amount bins
  - One-hot encoded variables for:
    - `Tipo de Proceso`
    - `Tipo de Contrato`
    - `Origen de los Recursos`
- Save the final dataframe to:
  - `vista_minable_secop_caqueta.csv`

---

## How to Run

1. **Clone the repository**

   ```bash
   git clone <your-repo-url>
   cd <your-repo-folder>
