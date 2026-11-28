# Web Analytics Project

Interactive analysis of technical skills, compensation, skill networks, and community structure in the technology job market.

## 1. Open the Project

Open the project folder in VS Code and run commands from the directory containing `WebAnalytics.py`.

```text
cd <project-directory>
```

## 2. Create a Virtual Environment

### Windows

```powershell
python -m venv .venv
.\.venv\Scripts\Activate
```

### macOS and Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

The terminal prompt should begin with `(.venv)` after activation.

## 3. Install Dependencies

```text
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For VS Code notebooks, register the environment as a Jupyter kernel:

```text
python -m ipykernel install --user --name web-analytics --display-name "Web Analytics"
```

Select the **Web Analytics** kernel in VS Code.

## 4. Required Project Data

Keep the generated data and analysis outputs in these locations:

```text
Datasets/
  final_combined_data_tech_only.csv
  job_skills_clean.csv
  skill_frequency_stats.csv
  skill_by_seniority.csv
  skill_by_workmode.csv
  skill_pair_stats.csv
  skill_by_source.csv

salary_model_results/
  regression/
    salary_analysis_sample.csv
    salary_coefficients.csv
    salary_model_results.csv

graph_analysis_results/
  centrality_results.csv
  communities.csv
  community_summary.csv
  coverage_summary.csv
  network_edges.csv
  network_summary.csv
  node_layout.csv
  skill_network.graphml
  figures/
```

## 5. Run the Analysis Pipeline

Run the analysis files in this order:

1. `02_skill_analysis.ipynb`
   - Creates skill demand, seniority, work-mode, pair, and cleaned-skill files.

2. `03_salary_model.py`

```text
python 03_salary_model.py
```

   - Creates salary regression tables and figures in `salary_model_results/`.

3. `04_graph_analysis.ipynb`
   - Creates network centrality, communities, edge tables, GraphML, and figures in `graph_analysis_results/`.

4. `Final_data_extraction.ipynb`
   - Rerun only when refreshing or recollecting source data.

## 6. Run the Streamlit Dashboard

```text
python -m streamlit run WebAnalytics.py
```

Open `http://localhost:8501` if the browser does not open automatically.

Press `Ctrl+C` in the terminal to stop the dashboard.

## 7. Dashboard Tabs

- **Full Market Overview:** posting, work-mode, seniority, and skill-demand trends
- **Salary Boost Simulator:** estimated salary lifts and compatibility with a selected skill stack
- **Custom Skill & Role Filter:** posting filters by role, level, work mode, and technical skills
- **Compensation Drivers & Pairs:** salary associations and high-paying skill co-occurrences
- **Skill Network & Communities:** centrality and Louvain-community exploration

## 8. Deactivate the Environment

```text
deactivate
```