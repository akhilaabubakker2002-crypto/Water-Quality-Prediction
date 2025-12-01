import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix


data=pd.read_csv("C:/Users/akhil/OneDrive/Desktop/Water Quaility/Water.csv")
df=pd.DataFrame(data)

df.isna().sum()

df["ph"]=df["ph"].fillna(df["ph"].mean())
df["tds"]=df["tds"].fillna(df["tds"].mean())
df["sulfate"]=df["sulfate"].fillna(df["sulfate"].mean())
df["conductivity"]=df["conductivity"].fillna(df["conductivity"].mean())


x=df.iloc[:,:-1]

y=df.iloc[:,-1]

print(df["potability"].min())
print(df["potability"].max())

print(df["potability"].value_counts())

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

scaler=StandardScaler()

x_train=scaler.fit_transform(x_train)
x_test=scaler.transform(x_test)

model=RandomForestClassifier(n_estimators=195,random_state=42,class_weight="balanced",max_depth=3)
model.fit(x_train,y_train)

y_pred=model.predict(x_test)

print(f"Accuracy:{accuracy_score(y_test,y_pred)}")
print(f"Classification Report:{classification_report(y_test,y_pred)}")
print(f"Confusion Matrix:{confusion_matrix(y_test,y_pred)}")


def predict_water_quality(values):
    
    data1=np.array(values).reshape(1,-1)
    scaled=scaler.transform(data1)
    pred=model.predict(scaled)[0]
    return "Potable" if pred==0 else "Not Potable" 



def get_suggestions(values):
    suggestions=[]
    feature_ranges={"ph":(6.5,8.5),
                        "hardness":(0,200),
                        "tds":(0,10000),
                        "chlorine":(0,4),
                        "sulfate":(0,400),
                        "conductivity":(0,500),
                        "organic_carbon":(0,15),
                        "trihalomethanes":(0,80),
                        "turbidity":(0,5)
                        }  
    
    treatment = {
        "low_ph": "Add alkaline minerals or baking soda.",
        "high_ph": "Use mild acidic treatment like a few drops of lemon/vinegar.",

        "high_hardness": "Use a water softener or RO filtration.",

        "high_tds": "Use RO filtration to reduce TDS.",

        "high_chlorine": "Use activated carbon filters.",

        "high_sulfate": "Use RO filtration to reduce sulfate.",

        "high_conductivity": "Use RO filtration to remove dissolved salts.",

        "high_organic_carbon": "Improve water source cleanliness or use activated carbon.",

        "high_trihalomethanes": "Use aeration or activated carbon filtration.",

        "high_turbidity": "Use sediment filters + boiling."
    }
    
    for feature, value in values.items():
        low, high=feature_ranges[feature]
        
        if value<low:
            key=f"low_{feature}"
            suggestions.append(f"{feature} is LOW ({value}) -- {treatment.get(f"low_{feature}","Improve water minerals")}")
        elif value>high:
            key=f"high_{feature}"
            suggestions.append(f"{feature} is HIGH ({value}) -- {treatment.get(f"high_{feature}","Consider Purification methods")}")    


    return suggestions

Test_values=[7,200,15000,7,300,400,10,60,4]
feature_list=["ph",
              "hardness",
              "tds",
              "chlorine",
              "sulfate",
              "conductivity",
              "organic_carbon",
              "trihalomethanes",
              "turbidity"
              ]
print("Test_input_values:")
for name,value in zip(feature_list,Test_values):
    print(f"{name} = {value}")
    
print(f"Prediction: {predict_water_quality(Test_values)}") 

value_dict=dict(zip(feature_list,Test_values))

print(f"Suggestions:{get_suggestions(value_dict)}") 


   
st.title("💧WATER QUALITY PREDICTION")
st.write("Use the sidebar to navigate between sections")

section=st.sidebar.radio("Select:",("Data Visualization","Predict Water Potability"))

if section=="Data Visualization" :
    st.header("📊 DATA VISUALIZATION")
    
    st.subheader("Accuracy")
    st.success(f"{accuracy_score(y_test,y_pred) * 100:.2f}%")
    
    

    st.subheader("Feature Importance")
    importances=model.feature_importances_
    feature_names=x.columns
    fig,ax=plt.subplots(figsize=(10,5))
    sns.barplot(x=importances,y=feature_names,ax=ax,palette="viridis")
    ax.set_title("Feature Importance")
    ax.set_xlabel("Importance Score")
    ax.set_ylabel("Features")
    st.pyplot(fig)
    
    
    st.subheader("Boxplots")
    for col in x.columns:
        fig,ax=plt.subplots()
        sns.boxplot(data=df, x=col, ax=ax, color='lightgreen')
        ax.set_xlabel(col)
        ax.set_ylabel("Values")
        ax.set_title(f"Boxplot of {col}")
        st.pyplot(fig)    
        
    st.subheader("Feature Distributions")
    for col in x.columns:
        fig, ax = plt.subplots()
        ax.hist(df[col], bins=25, color='skyblue', edgecolor='black')
        ax.set_title(f"Distribution of {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Frequency")
        st.pyplot(fig)   
        
    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm", ax=ax)
    ax.set_xlabel("Features")
    ax.set_ylabel("Features")
    st.pyplot(fig)
    
    
if section == "Predict Water Potability":
    st.header("🎯 Predict Water Potability")
    st.write("Enter values for each feature below:")

    feature_list = x.columns.tolist()
    user_input = []

    for col in feature_list:
        val = st.number_input(f"{col}", value=float(df[col].mean()))
        user_input.append(val)

    if st.button("Predict"):
        scaled_input = scaler.transform([user_input])
        prediction = model.predict(scaled_input)[0]
        
        st.subheader("Input values:")
        input_str = ", ".join([f"{f}={v}" for f, v in zip(feature_list, user_input)])
        
        
        user_dict=dict(zip(feature_list,user_input))
        suggestions=get_suggestions(user_dict)

        if prediction == 0:
            st.success("💧The water is POTABLE (✅Safe to Drink)")
        else:
            st.error("⚠️ The water is NOT POTABLE (❌Unsafe)")
            
        st.subheader("🧪TREATMENT SUGGESTIONS:")    
        if len(suggestions)==0:
            st.info("Water quality is within safer limits. No treatments needed!")
            
        else:
            for i in suggestions:
                st.write("💠",i)    
            
            
                      
   
   