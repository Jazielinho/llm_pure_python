# 01 — n-gram + smoothing + sampling

Un **modelo de lenguaje** asigna probabilidades al siguiente carácter.

## Qué vas a implementar tú
- `NGramModel.fit()` → conteos + probabilidades
- `NGramModel.generate()` → sampling con temperatura y top-k
- `NGramModel.internals()` → matrices/tablas para visualizar decisiones

## Experimento rápido
1) Pon `n=2`, `temperature=0.8`, `top-k=10` y genera 20 nombres
2) Sube temperatura a 1.3 y observa más diversidad
3) Desactiva smoothing y mira qué pasa cuando el contexto no existe
