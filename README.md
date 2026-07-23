# World Cup 2026 Refereeing

Projeto de análise de arbitragem a partir dos dados StatsBomb do Mundial de 2026.

## Fase 1: dataset de faltas

O script `scripts/build_fouls_dataset.py` cria um dataset em que cada linha representa um evento `Foul Committed`.

Entradas:

- `/Users/fernanda/Projetos/world-cup/data/raw/statsbomb/world_cup_2026/matches.json`
- `/Users/fernanda/Projetos/world-cup/data/raw/statsbomb/world_cup_2026/matches/<match_id>/v*/events.json`

Saidas:

- `/Users/fernanda/Projetos/world-cup/data/processed/refereeing/fouls_dataset.csv`
- `/Users/fernanda/Projetos/world-cup/data/processed/refereeing/fouls_dataset_summary.json`

Para regenerar:

```bash
python scripts/build_fouls_dataset.py
```

Campos principais:

- Identificacao: `foul_number`, `foul_id`, `event_id`, `match_id`, `event_index`
- Decisao: `card_type`, `yellow`, `red`, `second_yellow`, `no_card`, `card`
- Contexto da partida: `referee`, `stage`, `match_date`, `stadium`, `round`
- Contexto expandido: `referee_id`, `referee_country`, `stage_id`, `stadium_id`, `stadium_country`, `attendance`, `neutral_ground`, `match_status_360`
- Placar corrente: `home_score_before`, `away_score_before`, `score_diff`, `team_winning`, `team_drawing`, `team_losing`
- Evento StatsBomb: `minute`, `second`, `period`, `possession`, `play_pattern`, `counterpress`, `advantage`, `under_pressure`, `duration`, `location_x`, `location_y`

O placar corrente e calculado pelos gols ocorridos antes da falta, ordenados por `period` e `index`.
