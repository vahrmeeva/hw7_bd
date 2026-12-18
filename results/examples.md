# Примеры списков первых 10 рекомендаций

## Пользователь с самой короткой историей

userId = 36, число обучающих рейтингов: 14

Лучшие оценки в обучающей части:

- Enemy of the State (1998) (movieId 2353): 4.0
- Last of the Mohicans, The (1992) (movieId 1408): 3.5
- Bad Boys (1995) (movieId 145): 3.5
- Sling Blade (1996) (movieId 1358): 3.5
- Species (1995) (movieId 196): 3.0

**Первые 10**

| rank | movieId | фильм | score | source |
|---|---|---|---|---|
| 1 | 77736 | Crazy Stone (Fengkuang de shitou) (2006) | 3.649 | als |
| 2 | 3578 | Gladiator (2000) | 3.529 | als |
| 3 | 26647 | World Apart, A (1988) | 3.371 | als |
| 4 | 3916 | Remember the Titans (2000) | 3.360 | als |
| 5 | 96631 | Deathstalker II (1987) | 3.359 | als |
| 6 | 54286 | Bourne Ultimatum, The (2007) | 3.351 | als |
| 7 | 318 | Shawshank Redemption, The (1994) | 3.350 | als |
| 8 | 733 | Rock, The (1996) | 3.347 | als |
| 9 | 86237 | Connections (1978) | 3.334 | als |
| 10 | 457 | Fugitive, The (1993) | 3.330 | als |

## Пользователь с самой длинной историей

userId = 118205, число обучающих рейтингов: 6477

Лучшие оценки в обучающей части:

- Lord of the Rings: The Two Towers, The (2002) (movieId 5952): 5.0
- Cinema Paradiso (Nuovo cinema Paradiso) (1989) (movieId 1172): 5.0
- Beautiful Mind, A (2001) (movieId 4995): 5.0
- Sixth Sense, The (1999) (movieId 2762): 5.0
- Singin' in the Rain (1952) (movieId 899): 5.0

**Первые 10**

| rank | movieId | фильм | score | source |
|---|---|---|---|---|
| 1 | 77736 | Crazy Stone (Fengkuang de shitou) (2006) | 4.651 | als |
| 2 | 117909 | The Kiss (1900) | 4.597 | als |
| 3 | 86237 | Connections (1978) | 4.532 | als |
| 4 | 96631 | Deathstalker II (1987) | 4.484 | als |
| 5 | 90821 | Capricious Summer (Rozmarné léto) (1968) | 4.484 | als |
| 6 | 98795 | Jazz (2001) | 4.466 | als |
| 7 | 101850 | Death on the Staircase (Soupçons) (2004) | 4.464 | als |
| 8 | 25767 | Man Who Laughs, The (1928) | 4.435 | als |
| 9 | 70186 | Heimat - A Chronicle of Germany (Heimat - Eine deutsche Chronik) (1984) | 4.431 | als |
| 10 | 80195 | Shouting Fire: Stories from the Edge of Free Speech (2009) | 4.427 | als |

## Неизвестный пользователь (резервная стратегия)

userId = -1, число обучающих рейтингов: 0

**Первые 10**

| rank | movieId | фильм | score | source |
|---|---|---|---|---|
| 1 | 296 | Pulp Fiction (1994) | 57310.000 | popularity |
| 2 | 356 | Forrest Gump (1994) | 54646.000 | popularity |
| 3 | 318 | Shawshank Redemption, The (1994) | 53402.000 | popularity |
| 4 | 593 | Silence of the Lambs, The (1991) | 53083.000 | popularity |
| 5 | 480 | Jurassic Park (1993) | 48958.000 | popularity |
| 6 | 260 | Star Wars: Episode IV - A New Hope (1977) | 45324.000 | popularity |
| 7 | 110 | Braveheart (1995) | 45241.000 | popularity |
| 8 | 2571 | Matrix, The (1999) | 42284.000 | popularity |
| 9 | 589 | Terminator 2: Judgment Day (1991) | 42252.000 | popularity |
| 10 | 457 | Fugitive, The (1993) | 42136.000 | popularity |

## Короткий список ALS дополнен популярностью (избыточный список 12)

userId = 10575

**Только ALS**

| rank | movieId | фильм | score | source |
|---|---|---|---|---|

**ALS с резервной стратегией**

| rank | movieId | фильм | score | source |
|---|---|---|---|---|
| 1 | 296 | Pulp Fiction (1994) | 57310.000 | popularity |
| 2 | 356 | Forrest Gump (1994) | 54646.000 | popularity |
| 3 | 318 | Shawshank Redemption, The (1994) | 53402.000 | popularity |
| 4 | 593 | Silence of the Lambs, The (1991) | 53083.000 | popularity |
| 5 | 480 | Jurassic Park (1993) | 48958.000 | popularity |
| 6 | 260 | Star Wars: Episode IV - A New Hope (1977) | 45324.000 | popularity |
| 7 | 110 | Braveheart (1995) | 45241.000 | popularity |
| 8 | 2571 | Matrix, The (1999) | 42284.000 | popularity |
| 9 | 589 | Terminator 2: Judgment Day (1991) | 42252.000 | popularity |
| 10 | 457 | Fugitive, The (1993) | 42136.000 | popularity |

