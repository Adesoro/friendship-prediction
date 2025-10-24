This project uses machine learning to predict friendship request behavior on a social network called "FriendHook."

By combining user profile data with social graph metrics, this model predicts whether a user, when presented with a "friend-of-a-friend" (FoF) suggestion, will send a friend request and whether that request will be accepted.


## Project Overview

The core task is to predict user behavior from the `Observations.csv` dataset, which logs user interactions with FoF suggestions. The behavior is classified into three categories:

* **0:** No friend request sent.
* **1:** Friend request sent and accepted.
* **2:** Friend request sent and rejected.

The model is trained on a feature matrix (`X`) built from user profile data and complex graph metrics, with the `Behavior` column as the target label (`y`).


## Data

The analysis relies on three datasets:
* `friendhook/Profiles.csv`: Contains user profile information (ID, Sex, Relationship Status, Dorm, Major, Year).
* `friendhook/Friendships.csv`: The edge list defining the social graph (who is friends with whom).
* `friendhook/Observations.csv`: The training data, logging FoF suggestions and the user's resulting action (Sent, Accepted).


## Methodology

1.  **Data Loading & Preprocessing:**
    * Profile, Friendship, and Observation CSVs are loaded into Pandas DataFrames.
    * All categorical hash-codes (e.g., Profile_ID, Major, Dorm) are converted into numeric IDs for modeling.
    * Missing `Relationship_Status` values are treated as a distinct category.
    * The target variable `Behavior` (0, 1, or 2) is created from the `Sent` and `Accepted` columns.

2.  **Graph Construction:**
    * The `Friendships.csv` edge list is loaded into a `networkx` graph (`G`).
    * **Markov Clustering (MCL)** is used to identify 10 distinct social clusters within the graph.
    * Profile attributes (Sex, Major, Dorm, etc.) and the new `cluster_id` are assigned as attributes to each node in the graph.

3.  **Feature Engineering:**
    A comprehensive feature matrix (`X`) is built by extracting features for the `Profile_ID` (user), `Friend` (the mutual friend), and `FoF` (the suggestion) for each observation. Features include:
    * Network Features:
        * Edge Count: The degree (number of friends) of each person.
        * PageRank: The PageRank score of each person in the graph.
        * Shared Cluster: A binary feature checking if any two people (e.g., user and FoF) are in the same social cluster.
        * Friend-Sharing Likelihood: The probability that any two friends of a person are also friends with each other (similar to a local clustering coefficient).
    * Profile Features:
        * **Exact Values:** The `Sex`, `Relationship_Status`, and `Year` for each person.
        * **Equivalence:** Binary features checking for shared `Major` or `Dorm` between pairs of people.

4.  **Modeling and Evaluation:**
    * The dataset is split into training and test sets.
    * A `DecisionTreeClassifier` is trained to predict the `Behavior` class.
    * The model's performance is evaluated using the **F1-score (macro average)**.
    * `GridSearchCV` is used to optimize the `max_depth` hyperparameter, finding an optimal depth of 5.


## Key Dependencies

* `pandas`
* `numpy`
* `networkx`
* `matplotlib`
* `markov_clustering`
* `sklearn` (DecisionTreeClassifier, RandomForestClassifier, train_test_split, f1_score, GridSearchCV)
