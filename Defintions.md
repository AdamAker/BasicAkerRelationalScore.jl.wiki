This is a page which will define terms which might be unfamiliar to the reader.

## Feature

A variable which will be used to predict something. For example in the algebraic equation $y=a(x-x_0)^2+b$ where $x,y,a,b,x_0\in\mathbb{R}$, $x$ is the feature (also independent variable) which will determine what $y$ is by the algebraic equation.

## Target

A variable which is predicted from a feature. For example in algebraic the equation $y=a(x-x_0)^2+b$ where $x,y,a,b,x_0\in\mathbb{R}$, $y$ is the target (also dependent variable) which will be determined from $x$ via the algebraic equation.

## Parameter

A parameter is a value of a model which is determined by fitting a model to a dataset. For example given a dataset $(x,y)$ we might want to fit it to a model $f$ as defined by the algebraic equation $f(x)=a(x-x_0)^2+b$ where $x,y,a,b,x_0\in\mathbb{R}$. Now $a$, $b$, and $x_0$ are all parameters of the model $f$ and they must be determined by fitting $f$ to the dataset $(x,y)$. 

## Hyperparameter

An adjustable value used to change the fitting process of a model. For example given a dataset $(x,y)$ and a model $f$, we want to fit the data to the model. Let's say this model is given by $f(x)=a(x-x_0)^2+b$ where $a$, $b$, and $x_0$ are the parameters of the model. Now when fitting the data, we'll be happy if we get an error $\epsilon=|y-f(x)|$ of less than $.001$. So, whatever algorithm we'd use to fit our data to the model, we'll keep doing until $\epsilon<.001$. In this case $\epsilon$ is a hyperparameter.