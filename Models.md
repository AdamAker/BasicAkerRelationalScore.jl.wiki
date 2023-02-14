# What is a Model

## Example of a Simple Model

Models are a simplified representation of something in reality. In the context of science a model is something that relates some observation(s) in nature (things that we can measure), to others. For instance, if we say that observables $x$ and $y$ are **linearly related** then we are saying that we can predict $y$ from the function $f(x)=\alpha x + \beta$ or in other words $y=\alpha x+\beta$. In this case our set of observables is just $\lbrace x, y\rbrace$ and the model consists of a single function which connects $y$ and $x$ with parameters $\alpha$ and $\beta$. Since $x$ and $y$ were obtained from nature (they are our data), we don't get to choose them in order to make the pieces fit together; however, we do get to choose $\alpha$ and $\beta$. Often this takes the form fitting the model to the data by some algorithm. In the context of machine learning, this involves creating a cost function from the data and model parameters and then  iteratively updating the value model parameters by changes in the cost function with respect to the value of the old model parameters.

## General Definition of a Model

So, we can think of a model $M$ as a set of a functions, each of which map a collection of observables (variables that can be measured) to another. In more precise mathematical terms, Given the following:
1. A set of observables $O$ 
2. A set of parameters $P$
3. Index sets $I=\lbrace 1,2,...,N \rbrace$ (the number of relations in the model) and $J=\lbrace 1,2,...,M \rbrace$ (number of parameters in the model
4. An $m$-tuple of observables $D_i$ and some other set $C_i$, a **model** is the set:

$$M=\lbrace f_{i}:D_i\rightarrow C_i | i\in I\rbrace$$

## Deterministic Models

The linear model presented above is an example of a deterministic model i.e given a quantity $x$, the model will give me a definite value of $y$. In such models, the $C_i$'s must be an $n$-tuple of observables. This is because deterministic models must make direct predictions given known values of the inputs.

## Probabilistic Models

The goal of constructing a probabilistic model is different from constructing a deterministic one: we often do this when constructing a deterministic model isn't feasible or just too much effort. Take a coin flip and suppose we performed a coin toss in a vacuum chamber using a machine which can fairly accurately apply a torque to the coin to flip it and control its initial orientation with respect to the ground. We should, in principle, be able to predict which side the coin will land on, heads or tails, using Newtonian mechanics. 

If air resistance is present, we have an inconsistent launch mechanism, or launching platform ( our thumb), then it will be difficult to predict which side the coin will land on. So we'll take a different route to try to describe the coin flip which starts with defining the space of all possible outcomes of the coin toss experiment. This is simple enough, the outcome space is just 

$$\Omega = \lbrace \text{H},\text{T} \rbrace$$

The next step is to define a random variable $X:\Omega\rightarrow\mathbb{R}$ which will map each outcome to a real number 

$$X(\omega):= 0 \text{ if } \omega=\text{H} \text{ or } X(\omega):=1 \text{ if } \omega=\text{T} $$

The actual number assigned to a given outcome isn't very important, but the construction of the probability of an event occurring is. For instance if we assume the coin is fair, then we know

$$P(X=0)=\frac{1}{2} \text{ and } P(X=1)=\frac{1}{2}$$. 

We can also discuss concepts like the mean 

$$\mu :=\sum\limits_{\omega\in\Omega}X(\omega)P(X(\omega))$$

