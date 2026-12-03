from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import (
    all_flow,
    train_flow,
    predict_flow,
    evaluate_flow,
    code_flow,
)

TIMEZONE = "Africa/Tunis"


def main():
    print("=" * 60)
    print("CREATION DES DEPLOIEMENTS PREFECT")
    print("=" * 60)

    deployments = [
        # Tous les jours à 02:00
        all_flow.to_deployment(
            name="all-daily",
            schedules=[
                Cron("0 2 * * *", timezone=TIMEZONE)
            ],
            tags=["wine-quality", "daily"],
        ),

        # Chaque lundi à 03:00
        train_flow.to_deployment(
            name="train-weekly",
            schedules=[
                Cron("0 3 * * 1", timezone=TIMEZONE)
            ],
            tags=["wine-quality", "training"],
        ),

        # Chaque heure
        predict_flow.to_deployment(
            name="predict-hourly",
            schedules=[
                Cron("0 * * * *", timezone=TIMEZONE)
            ],
            tags=["wine-quality", "prediction"],
        ),

        # Déclenchement manuel
        evaluate_flow.to_deployment(
            name="evaluate-manual",
            tags=["wine-quality", "evaluation"],
        ),

        # Déclenchement manuel
        code_flow.to_deployment(
            name="code-manual",
            tags=["wine-quality", "quality-check"],
        ),
    ]

    print("\n5 deployments vont être enregistrés.")
    print("Les flows planifiés seront surveillés par Prefect.")
    print("Appuie sur CTRL+C pour arrêter le processus.")

    serve(*deployments)


if __name__ == "__main__":
    main()
