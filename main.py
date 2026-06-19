# main.py
# A  recommendation system.
# It asks the user for their favorite movie genre and recommends
# matching movies from our small dataset (no AI/ML libraries needed).

from data import movies


def get_available_genres():
    """
    Look through the dataset and collect every unique genre.
    This is used to show the user what options exist.
    """
    genres = []
    for movie in movies:
        if movie["genre"] not in genres:
            genres.append(movie["genre"])
    return genres


def recommend_movies(user_genre, max_results=5):
    """
    Compare the user's genre with each movie's genre.
    If they match (ignoring uppercase/lowercase), add it to the list.
    Stop once we have enough recommendations.
    """
    recommendations = []

    for movie in movies:
        if movie["genre"].lower() == user_genre.lower():
            recommendations.append(movie["title"])

        if len(recommendations) == max_results:
            break  # we have enough recommendations, stop looking

    return recommendations


def main():
    print("=" * 45)
    print("   🎬  Simple Movie Recommendation System")
    print("=" * 45)

    # Show the user what genres are available so they know what to type
    available_genres = get_available_genres()
    print("\nAvailable genres:", ", ".join(available_genres))

    # Get input from the user
    user_genre = input("\nEnter your favorite genre: ").strip()

    # Run our simple matching logic
    results = recommend_movies(user_genre)

    # Show the results
    if results:
        print(f"\n✅ Here are some {user_genre.title()} movies you might like:\n")
        for i, title in enumerate(results, start=1):
            print(f"{i}. {title}")
    else:
        print(f"\n❌ Sorry, no movies found for '{user_genre}'.")
        print("Try one of these genres:", ", ".join(available_genres))

    print("\nThanks for using the recommender! 🍿")


# This makes sure main() only runs when we execute this file directly,
# not when it's imported somewhere else.
if __name__ == "__main__":
    main()
