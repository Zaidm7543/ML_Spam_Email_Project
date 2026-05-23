import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

def plot_confusion(y_test, pred):
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt='d')
    plt.title("Confusion Matrix")
    plt.show()

def plot_distribution(df):
    df['label'].value_counts().plot(kind='bar')
    plt.title("Spam vs Ham Distribution")
    plt.show()
