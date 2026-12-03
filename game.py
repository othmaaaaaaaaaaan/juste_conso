import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

VARIABLES = ["weight", "horsepower", "cylinders"]
TARGET = "conso_l100km"


def train_ai(path="cars.csv"):
    cars = pd.read_csv(path)
    cars["conso_l100km"] = 235.215 / cars["mpg"]
    
    X = cars[VARIABLES]
    y = cars[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    modele = LinearRegression()
    modele.fit(X_train, y_train)

    test = cars.loc[X_test.index]
    return modele, test


def read_propositions(text):
    try:
        value = float(str(text).strip().replace(",", "."))
    except ValueError:
        return None

    if value <= 0:
        return None

    return value


def compare(proposition_player, proposition_ai, real_value):
    ecart_player = abs(proposition_player - real_value)
    ecart_ai = abs(proposition_ai - real_value)

    if ecart_player < ecart_ai:
        return "player"
    elif ecart_ai < ecart_player:
        return "ai"
    else:
        return "draw"


def play_game(modele, test, nb_rounds=5):
    cars = test.sample(nb_rounds)
    score_player = 0
    score_ai = 0
    erreurs_player = []
    erreurs_ai = []

    for manche, (_, car) in enumerate(cars.iterrows(), start=1):
        print(
            f"\nManche {manche} : {car['car_name']} - "
            f"poids : {car['weight']}, puissance : {car['horsepower']}, cylindres : {car['cylinders']}"
        )

        proposition_player = None
        while proposition_player is None:
            saisie = input("Votre estimation (L/100 km) : ")
            proposition_player = read_propositions(saisie)
            if proposition_player is None:
                print("Saisie invalide : entrez un nombre strictement positif.")

        x_car = pd.DataFrame([car[VARIABLES]])
        proposition_ai = float(modele.predict(x_car)[0])
        real_value = float(car[TARGET])

        gagnant = compare(proposition_player, proposition_ai, real_value)
        if gagnant == "player":
            score_player += 1
        elif gagnant == "ai":
            score_ai += 1

        erreurs_player.append(abs(proposition_player - real_value))
        erreurs_ai.append(abs(proposition_ai - real_value))

        print(
            f"Vraie conso : {real_value:.2f} | Vous : {proposition_player:.2f} | "
            f"IA : {proposition_ai:.2f} -> gagnant : {gagnant}"
        )
        print(f"Score : vous {score_player} - {score_ai} IA")

    erreur_moy_player = sum(erreurs_player) / len(erreurs_player)
    erreur_moy_ai = sum(erreurs_ai) / len(erreurs_ai)

    print("\nPartie terminée !")
    print(f"Votre erreur moyenne : {erreur_moy_player:.2f} L/100 km")
    print(f"Erreur moyenne de l'IA : {erreur_moy_ai:.2f} L/100 km")


if __name__ == "__main__":
    modele, test = train_ai()
    play_game(modele, test)