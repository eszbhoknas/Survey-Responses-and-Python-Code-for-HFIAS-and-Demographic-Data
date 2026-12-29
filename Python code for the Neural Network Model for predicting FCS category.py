import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical

df = pd.read_csv("SURVEY RESPONSES.csv")

df = df.rename(columns={
    "Cereals(rice ,maize) and tubers(potatoes, sweet potatoes)": "cereals",
    "Pulses and nuts(beans,peanut,peas, etc)": "pulses",
    "Vegetables": "vegetables",
    "Fruits": "fruits",
    "Meat and fish(all types)": "meat",
    "Dairy products(milk,yoghurt,cheese, etc)": "dairy",
    "Sugar, honey": "sugar",
    "Oil, fat, butter": "oil"
})

food_columns = ['cereals', 'pulses', 'vegetables', 'fruits',
                'meat', 'dairy', 'sugar', 'oil']
df[food_columns] = df[food_columns].apply(pd.to_numeric, errors='coerce')

df['FCS'] = (
    df['cereals'] * 2 +
    df['pulses'] * 3 +
    df['vegetables'] * 1 +
    df['fruits'] * 1 +
    df['meat'] * 4 +
    df['dairy'] * 4 +
    df['sugar'] * 0.5 +
    df['oil'] * 0.5
)

def fcs_to_category(score):
    if pd.isna(score):
        return None
    elif score <= 21:
        return 'Poor'
    elif 21 < score <= 35:
        return 'Borderline'
    else:
        return 'Acceptable'

df['FCS_Status'] = df['FCS'].apply(fcs_to_category)

df = df.dropna(subset=food_columns + ['FCS_Status'])

X = df[food_columns].values
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df['FCS_Status'])
y_cat = to_categorical(y)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_cat, test_size=0.2, random_state=42)

model = Sequential([
    Dense(32, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(16, activation='relu'),
    Dense(3, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

loss, accuracy = model.evaluate(X_test, y_test)
print(f"\nTest Accuracy: {accuracy:.2f}")

print(f"\nTotal samples: {len(df)}")
print(f"Training set size: {len(X_train)}")
print(f"Test set size: {len(X_test)}")

y_test_labels = np.argmax(y_test, axis=1)
true_names = label_encoder.inverse_transform(y_test_labels)
actual_counts = pd.Series(true_names).value_counts()

y_pred_probs = model.predict(X_test)
y_pred_labels = np.argmax(y_pred_probs, axis=1)
pred_names = label_encoder.inverse_transform(y_pred_labels)
predicted_counts = pd.Series(pred_names).value_counts()

print("\nActual Counts (Test Set):")
print(actual_counts)
print("\nPredicted Counts (Test Set):")
print(predicted_counts)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

categories = ['Poor', 'Borderline', 'Acceptable']
actual_values = [actual_counts.get(cat, 0) for cat in categories]
pred_values = [predicted_counts.get(cat, 0) for cat in categories]

x = np.arange(len(categories))
width = 0.25

plt.figure(figsize=(6, 4))
plt.bar(x - width/2, actual_values, width,
        label='Actual (Test)', color='skyblue')
plt.bar(x + width/2, pred_values, width,
        label='Predicted (Test)', color='lightgreen')

plt.xticks(x, categories)
plt.ylabel("Count")
plt.title("Actual vs Predicted Counts (Test Set Only)")
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

cm = confusion_matrix(true_names, pred_names, labels=categories)

plt.figure(figsize=(5, 3))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=categories, yticklabels=categories)

plt.title("Confusion Matrix: Actual vs Predicted (Test Set)")
plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")
plt.show()