import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from google.colab import files

df = pd.read_csv("SURVEY RESPONSES.csv")

hfias_map = {
    'Never': 0,
    'Rarely( 1 - 2 times)': 1,
    'Sometimes(3 - 10 times)': 2,
    'Often(more than 10 times)': 3
}

hfias_columns = df.columns[10:19]
for col in hfias_columns:
    df[col] = df[col].map(hfias_map)

df["HFIAS_Score"] = df[hfias_columns].sum(axis=1)

def new_hfias_category(score):
    if score <= 1:
        return "Food Secure"
    elif score <= 5:
        return "Mild"
    elif score <= 11:
        return "Moderate"
    else:
        return "Severe"

df["HFIAS_Category"] = df["HFIAS_Score"].apply(new_hfias_category)

features = list(hfias_columns) + [
    'Gender', 'Age range?', 'Level or Year',
    'What is your family size',
    'Place of residence when school is in session.',
    'What is your Region of residence',
    'How many sources of income do you have (e.g 1,2 ...)',
    'What is the range of income you get in a month when school is in session(In Ghana cedis)'
]

X = df[features]
y = df["HFIAS_Category"]

X_encoded = pd.get_dummies(X)
column_names = X_encoded.columns
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
y_categorical = to_categorical(y_encoded)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y_categorical, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = Sequential([
    Dense(64, input_dim=X_train.shape[1], activation='relu'),
    BatchNormalization(),
    Dropout(0.4),
    Dense(32, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(4, activation='softmax')
])

optimizer = Adam(learning_rate=0.0005)
model.compile(optimizer=optimizer,
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

loss, accuracy = model.evaluate(X_test, y_test)
print(f"\nTest Accuracy: {accuracy:.2f}")

y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_test, axis=1)

print("\nClassification Report:\n")
print(classification_report(y_true, y_pred_classes, target_names=label_encoder.classes_))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_true, y_pred_classes))

output_dir = "/content/hfias_outputs"
os.makedirs(output_dir, exist_ok=True)

cm = confusion_matrix(y_true, y_pred_classes)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
cm_path = os.path.join(output_dir, "confusion_matrix.png")
plt.savefig(cm_path)
plt.show()
print(f"\n Confusion matrix heatmap saved to: {cm_path}")

X_encoded_all = pd.get_dummies(X)
X_encoded_all = X_encoded_all.reindex(columns=column_names, fill_value=0)
X_scaled_all = scaler.transform(X_encoded_all)

y_pred_all = model.predict(X_scaled_all)
y_pred_all_classes = np.argmax(y_pred_all, axis=1)
df['Predicted_HFIAS_Category'] = label_encoder.inverse_transform(y_pred_all_classes)

full_counts = df['Predicted_HFIAS_Category'].value_counts().sort_index()
full_percent = (full_counts / full_counts.sum() * 100).round(2)
print("\nFull Dataset Distribution:")
print(pd.DataFrame({'Count': full_counts, 'Percentage': full_percent}))

y_test_labels = np.argmax(y_test, axis=1)
y_test_true = label_encoder.inverse_transform(y_test_labels)
y_test_predicted = label_encoder.inverse_transform(y_pred_classes)

test_results = pd.DataFrame({
    'True': y_test_true,
    'Predicted': y_test_predicted
})

test_counts = test_results['Predicted'].value_counts().sort_index()
test_percent = (test_counts / test_counts.sum() * 100).round(2)
print("\nTest Set Distribution:")
print(pd.DataFrame({'Count': test_counts, 'Percentage': test_percent}))

actual_counts = pd.Series(y_test_true).value_counts().sort_index()
predicted_counts = pd.Series(y_test_predicted).value_counts().sort_index()

comparison_df = pd.DataFrame({
    'Actual': actual_counts,
    'Predicted': predicted_counts
}).reindex(label_encoder.classes_).fillna(0)

print("\nActual vs Predicted Counts (Test Set):\n")
print(comparison_df)

plt.figure(figsize=(8, 5))
comparison_df.plot(kind='bar')
plt.title("Actual vs Predicted Food Security Categories (Test Set)")
plt.ylabel("Count")
plt.xticks(rotation=45)
plt.legend(title="Legend")
plt.tight_layout()

comparison_plot_path = os.path.join(output_dir, "actual_vs_predicted_test.png")
plt.savefig(comparison_plot_path)
plt.show()
print(f"\n Actual vs Predicted plot saved to: {comparison_plot_path}")

plt.figure(figsize=(8, 5))
plt.plot(history.history['accuracy'], label='Training Accuracy', color='blue')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', color='orange')
plt.title('Model Accuracy Over 100 Epochs')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "model_accuracy_over_100_epochs.png"))
plt.show()

plt.figure(figsize=(7, 4))
plt.plot(history.history['loss'], label='Training Loss', color='red')
plt.plot(history.history['val_loss'], label='Validation Loss', color='green')
plt.title('Model Loss Over 100 Epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss (Categorical Crossentropy)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "model_loss_over_100_epochs.png"))
plt.show()

df[['HFIAS_Score', 'HFIAS_Category', 'Predicted_HFIAS_Category']].to_csv(f"{output_dir}/full_predictions.csv", index=False)
pd.DataFrame({'Count': full_counts, 'Percentage': full_percent}).to_csv(f"{output_dir}/full_distribution.csv")
pd.DataFrame({'Count': test_counts, 'Percentage': test_percent}).to_csv(f"{output_dir}/test_distribution.csv")

print(f"\n All result files saved to: {output_dir}")