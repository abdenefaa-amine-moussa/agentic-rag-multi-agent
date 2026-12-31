# Analyse comparative : RAG Classique vs Agentic RAG (Multi-Agent)

## 1. Synthèse globale

- **Score moyen (couverture mots-clés)** : RAG Classique = `0.248` | Agentic RAG = `0.749`
- **Latence moyenne / question** : RAG Classique = `5.77 s` | Agentic RAG = `13.99 s`
- **Tokens moyens / question** : RAG Classique = `914` | Agentic RAG = `2416`
- **Appels LLM moyens / question** : RAG Classique = `1.00` | Agentic RAG = `2.36`

## 2. Comparaison par catégorie (Sources identiques vs Valeur ajoutée SQL & Web)

| block               |   naive_score |   agentic_score |   naive_latency_s |   agentic_latency_s |   naive_total_tok |   agentic_total_tok |
|:--------------------|--------------:|----------------:|------------------:|--------------------:|------------------:|--------------------:|
| doc_only            |         0.683 |           0.867 |             3.219 |               5.229 |           1109.25 |             2194.25 |
| guardrail_off_topic |         0     |           1     |             6.72  |               0.004 |            534    |                0    |
| multi_2_doc_sql     |         0     |           0.584 |             6.772 |              21.978 |            714.5  |             3805.5  |
| multi_3_doc_sql_web |         0     |           0.6   |             7.921 |              32.587 |           1074    |             3880    |
| sql_only            |         0     |           0.5   |             7.838 |              20.109 |            779.5  |             2126.5  |
| web_only            |         0     |           1     |             6.722 |              16.217 |           1021    |             2056    |


## 3. Détail par question

| id   | block               | actual_agents   |   naive_score |   agentic_score |   naive_latency_s |   agentic_latency_s |   agentic_calls |
|:-----|:--------------------|:----------------|--------------:|----------------:|------------------:|--------------------:|----------------:|
| B1   | doc_only            | doc             |         0.4   |           0.8   |             0.981 |               1.524 |               2 |
| B2   | doc_only            | doc             |         0.333 |           0.667 |             0.876 |               1.736 |               2 |
| B3   | doc_only            | doc             |         1     |           1     |             0.962 |               5.377 |               2 |
| B4   | doc_only            | doc             |         1     |           1     |            10.058 |              12.28  |               2 |
| B5   | sql_only            | sql             |         0     |           1     |             7.83  |              20.333 |               3 |
| B6   | sql_only            | sql             |         0     |           0     |             7.847 |              19.885 |               3 |
| B7   | web_only            | web             |         0     |           1     |             6.722 |              16.217 |               2 |
| B8   | multi_2_doc_sql     | sql,doc         |         0     |           0.667 |             6.725 |              22.003 |               3 |
| B9   | multi_2_doc_sql     | sql,doc         |         0     |           0.5   |             6.818 |              21.954 |               3 |
| B10  | multi_3_doc_sql_web | doc,sql,web     |         0     |           0.6   |             7.921 |              32.587 |               4 |
| B11  | guardrail_off_topic |                 |         0     |           1     |             6.72  |               0.004 |               0 |