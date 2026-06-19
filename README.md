# 🎬 Simple AI Movie Recommendation System

A beginner-friendly Python project that recommends movies based on the
genre you like. No machine learning, no complex math — just simple
Python logic (loops + if-else) doing the "matching" for you.


## 📌 Problem Statement

When people don't know what to watch, they usually scroll endlessly
through streaming apps. This project solves a tiny version of that
problem: tell the program your favorite genre, and it instantly gives
you a short, curated list of movies to try.

## 💡 How It Works (Simple Explanation)

1. We have a small "dataset" (`data.py`) — just a list of movies,
   where each movie has a `title` and a `genre`.
2. The program asks you to type your favorite genre (e.g. `Action`).
3. It loops through the movie list and checks: *"Does this movie's
   genre match what the user typed?"*
4. Every match gets added to a recommendations list.
5. Once it finds up to 5 matches, it stops and prints them out.

That's it — no AI model, no training, just simple comparison logic
(`if movie["genre"].lower() == user_genre.lower()`), similar to how
very basic recommendation engines work before real machine learning
is introduced.

## 📁 Project Structure

```
ai_recommendation_system/
│
├── data.py      # The dataset: a list of movies with genres
├── main.py      # The main program: takes input & shows recommendations
└── README.md    # This file
```


## 🧠 What This Project Teaches

- Working with lists and dictionaries in Python
- Using loops (`for`) and conditionals (`if`)
- Taking user input with `input()`
- Organizing code across multiple files (`import`)
- The basic *idea* behind recommendation systems before adding
  real AI/ML on top
