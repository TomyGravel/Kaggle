# 🚀 Spaceship Titanic - Kaggle Competition

## 📋 Description

In this competition, your task is to predict whether a passenger was transported to an alternate dimension during the Spaceship Titanic's collision with the spacetime anomaly. To help you make these predictions, you're given a set of personal records recovered from the ship's damaged computer system.

---

## 📁 Dataset Files

| File | Description |
|------|-------------|
| `train.csv` | Personal records for about two-thirds (~8700) of the passengers, to be used as training data |
| `test.csv` | Personal records for the remaining one-third (~4300) of the passengers, to be used as test data |
| `sample_submission.csv` | A submission file in the correct format |

---

## 📊 Data Fields

### Training & Test Data (`train.csv` / `test.csv`)

| Column | Type | Description |
|--------|------|-------------|
| `PassengerId` | String | A unique Id for each passenger. Format: `gggg_pp` where `gggg` = group ID, `pp` = number within group. People in a group are often family members, but not always |
| `HomePlanet` | String | The planet the passenger departed from, typically their planet of permanent residence |
| `CryoSleep` | Boolean | Indicates whether the passenger elected to be put into suspended animation for the duration of the voyage. Passengers in cryosleep are confined to their cabins |
| `Cabin` | String | The cabin number where the passenger is staying. Format: `deck/num/side` where side = `P` (Port) or `S` (Starboard) |
| `Destination` | String | The planet the passenger will be debarking to |
| `Age` | Float | The age of the passenger |
| `VIP` | Boolean | Whether the passenger has paid for special VIP service during the voyage |
| `RoomService` | Float | Amount the passenger has billed at the Room Service |
| `FoodCourt` | Float | Amount the passenger has billed at the Food Court |
| `ShoppingMall` | Float | Amount the passenger has billed at the Shopping Mall |
| `Spa` | Float | Amount the passenger has billed at the Spa |
| `VRDeck` | Float | Amount the passenger has billed at the VR Deck |
| `Name` | String | The first and last names of the passenger |
| `Transported` | Boolean | **Target variable** - Whether the passenger was transported to another dimension |

### Submission File (`sample_submission.csv`)

| Column | Type | Description |
|--------|------|-------------|
| `PassengerId` | String | Id for each passenger in the test set |
| `Transported` | Boolean | The target prediction (`True` or `False`) |

---

## 🎯 Objective

Predict the `Transported` column for each passenger in the test set:
- `True` - Passenger was transported to another dimension
- `False` - Passenger was NOT transported

---

## 📂 Project Structure

```
Spaceship Titanic/
├── dataset/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── src/
│   └── ...
├── requirements.txt
├── activate-venv.sh
├── desactivate-venv.sh
└── README.md
```

---

## 🚀 Getting Started

1. **Activate the virtual environment:**
   ```bash
   source activate-venv.sh
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the exploration script:**
   ```bash
   python3 ./src/Exploration.py
   ```

---

## 📝 Notes

- The `PassengerId` contains valuable group information that could be used for feature engineering
- `CryoSleep` passengers are confined to their cabins - this might affect their spending behavior
- Cabin information can be split into `deck`, `num`, and `side` for additional features
- Spending columns (`RoomService`, `FoodCourt`, `ShoppingMall`, `Spa`, `VRDeck`) could be combined or analyzed for patterns
