import streamlit as st
import pandas as pd
from sklearn . m o d e l _ s e l e c t i o n import t r a i n _ t e s t _ s p l i t
from sklearn . l i n e a r _ m o d e l import L o g i s t i c R e g r e s s i o n
from sklearn . p r e p r o c e s s i n g import S t a n d a r d S c a l e r
from sklearn . metrics import accuracy_score , c o n f u s i o n _ m a t r i x
import seaborn as sns
import m at pl ot li b . pyplot as plt
st . title ( " Titanic Survival Pre di ct io n " )
file = st . f i l e _ u p l o a d e r ( " Upload Titanic CSV "
, type = " csv " )
if file :
df = pd . read_csv ( file )
df [ ’ Age ’] = df [ ’ Age ’ ]. fillna ( df [ ’ Age ’ ]. median () )
df [ ’ Fare ’] = df [ ’ Fare ’ ]. fillna ( df [ ’ Fare ’ ]. median () )
df . dropna ( subset =[ ’ Embarked ’] , inplace = True )
df = pd . g e t _ d u m m i e s ( df , columns =[ ’ Sex ’
,
’ Embarked ’] , dro p_ fi rs t = True )
features = [ ’ Pclass ’
,
’ Age ’
,
’ SibSp ’
’ Parch ’
’ Fare ’
,
,
,
’ Sex_male ’
’
,
Em ba rk ed _Q ’
,
’ E mba rk ed _S ’]
X = df [ features ]
y = df [ ’ Survived ’]
X_train , X_test , y_train , y_test = t r a i n _ t e s t _ s p l i t (X , y , test_size =0.2 ,
r a n d o m _ s t a t e =42)
scaler = S t a n d a r d S c a l e r ()
X_train = scaler . f i t _ t r a n s f o r m ( X_train )
X_test = scaler . transform ( X_test )
model = L o g i s t i c R e g r e s s i o n ( max_iter =1000)
model . fit ( X_train , y_train )
y_pred = model . predict ( X_test )
st . write ( f " Accuracy : { a c c u r a c y _ s c o r e ( y_test , y_pred ) :.2 f } " )
fig , ax = plt . subplots ()
sns . heatmap ( c o n f u s i o n _ m a t r i x ( y_test , y_pred ) , annot = True , cmap = ’ Blues ’
,
ax = ax )
st . pyplot ( fig )
