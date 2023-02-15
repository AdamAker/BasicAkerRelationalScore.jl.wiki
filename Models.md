# What is a Model

Models are a simplified representation of something in reality. In the context of science a model is something that relates some observation(s) in nature (things that we can measure), to other observations. For instance, if we say that observables $x$ and $y$ are **linearly related** then we are saying that we can construct a model which will predict $y$ from the function $f(x)=\alpha x + \beta$ by letting $y=\alpha x+\beta$. In this case our set of observables is just $\lbrace x, y\rbrace$ and the model consists of a single function which connects $y$ and $x$ with parameters $\alpha$ and $\beta$. Since $x$ and $y$ were obtained from nature (they are our data), we don't get to choose them in order to make the pieces fit together; however, we do get to choose $\alpha$ and $\beta$. Often this takes the form fitting the model to the data by some algorithm. In the context of machine learning, this involves creating a cost function from the data and model parameters and then iteratively updating the value model parameters by changes in the cost function with respect to the value of the old model parameters.

So we know that models need: a set of observables, to establish predictive connections between those observables, and a set of parameters which allows us to fit the data to the model through some algorithm. So, we can think of a model $M$ as a set of a functions, each of which map a collection of observables (variables that can be measured) to another. In more precise mathematical terms, Based off of these three considerations, consider the following definition of a model.

## General Definition of a Model

Given the following:
1. A set of observables $O$ 
2. A set of parameters $P$
3. Index sets $I=\lbrace 1,2,...,N \rbrace$ (the number of relations in the model) and $J=\lbrace 1,2,...,M \rbrace$ (number of parameters in the model
4. An $m$-tuple of observables $D_i$ and some other set $C_i$, a **model** is the set:

$$M=\lbrace f_{i}:D_i\rightarrow C_i | i\in I\rbrace$$

So, now that there is a definition of a model, what kind of models can be constructed with this definition in mind?

### An Example: Tossing a Newtonian Coin

Suppose we performed a coin toss in a vacuum chamber using a machine which can fairly accurately apply a torque to the coin to flip it and control its initial orientation with respect to the ground. We should, in principle, be able to predict fairly accurately which side the coin will land on. Since we know the applied torque and the initial position and orientation of the coin, then we can use Newtonian mechanics to predict the final orientation of the coin as it impacts the ground. From here we should be able to again use Newtonian mechanics to find the orientation after the coin impacts the ground since this will just be another exerted torque. The process will look something like this

**Note: don't worry if you don't follow the math/physics in this example, the takeaway is that building a deterministic model from first principles is possible in the case of tossing a coin.**

We can use the kinematic model to find the final orientation of the coin. 

1. Since there is a uniform acceleration due to gravity $g$ acting on the center of mass, then we know the acceleration $a_{\bar{y}}$ of the 
   center of mass is given by:

   $$a_{\bar{y}}=-g$$ 

   Since $a_{\bar{y}}=\frac{dv_{\bar{y}}}{dt}$, then that implies that $v_{\bar{y}}(t)=v_{\bar{y}_0}-gt$

   Also because $v_{\bar{y}}(t)=\frac{d\bar{y}}{dt}$, then $\bar{y}(t)=\bar{y}(0)+v_{\bar{y}_0}t-\frac{1}{2}gt^2$

   $$\bar{y}(t) = \bar{y}(0)+v_{\bar{y}_0}t-\frac{1}{2}gt^2$$

   The initial location of the coin's center of mass $\bar{y}(0)$ will start at $0$. So we have the first function connecting 
   observables $\bar{y}$, $t$, $v_{\bar{y}(0)}$, and $g$.

   $$\bar{y}(t) =v_{\bar{y}0}t-\frac{1}{2}gt^2$$

2. Next, we know that the when the coin is in the air, there will be no external torque acting on the coin so that its angular acceleration 
   $\alpha$ is given by:

   $$\alpha =0 $$

   Since $\alpha=\frac{d\omega}{dt}$, then $\omega(t)=\omega_0$ 

   Since $\omega(t)=\frac{d\theta(t)}{dt}$, then it follows that:

   $$\theta(t)=\theta_0+\omega_0t$$

   The initial angular displacement of the coin will be $0$ so that $\theta(0)=\theta_0=0$

   $$\theta(t)=\omega_0t$$

   We know have our second connection between observables $\theta$, $t$ and $\omega_0$

3. In general the coin will impact the ground such that there will be a net displacement of the center of mass from its launch height since 
   its edge will be at a height $y(t)$ given by

   $$y(t)=\bar{y}(t)+r\sin(\theta(t))$$ 

   We know that $\theta(t)=\omega_0t$, so this function becomes

   $$y(t)=\bar{y}(t)+r\sin(\omega_0t)$$

   This is the third and final connection we need between the location of the edge of the coin $y$, the location of the center of mass of the 
   coin $\bar{y}$ and $t$, the radius of the coin $r$, and the initial angular velocity $\omega_0$.

Now, let's see if we can use these connections of the model to predict the final position of the coin!

At the time of impact of the edge of the coin with the ground $t_f$, $y(t_f)=0$ so that using the 3rd connection (equation)

$$0=\bar{y}(t_f)+r\sin(\omega t_f)$$ 

or equivalently

$$\bar{y}(t_f)=-r\sin(\omega_0t_f)$$

Now using the 1st connection (equation)

$$\bar{y}(t_f) =v_{0y}t_f-\frac{1}{2}gt_f^2$$

We can set these two equations equal to each other to get

$$-r\sin(\omega_0t_f)=v_{0y}t_f-\frac{1}{2}gt_f^2$$

Lastly, we can elimnate $v_{0y}$ from the equation by use of $v_{0y}=r\omega_0$ (another equation) to get

$$0=r\omega_0t_f-\frac{1}{2}gt_f^2+r\sin(\omega_0t_f)$$

We can numerically solve this non-linear equation to get the $t_f$ and thus $\theta(t_f)$ which for some choices of $\omega_0$ will give us a $\theta$ between $0$ and $\pi$. We can't really choose $g$ since it is given to us by nature.

Finally, let's define the following function $c:[0,2\pi)\rightarrow\lbrace \text{H},\text{T}\rbrace$ by the following:

$$c(\theta):=\begin{cases}
\text{H} \text{ if } \theta\in\Big(0,\frac{\pi}{2}\Big)\cup\Big(\frac{3\pi}{2},2\pi\Big)\\
\text{T} \text{ if } \theta\in\Big(\frac{\pi}{2},\frac{3\pi}{2}\Big)
\end{cases}$$

or in words

1. If $0\leq \theta(t_f)< \frac{\pi}{2}$, then the coin lands in its original orientation $\theta(t>t_f)=0$ (Heads).
2. If $\frac{\pi}{2}<\theta(t_f)\leq\pi$, then the coin lands in the opposite orientation $\theta(t>t_f)=\pi$ (Tails).
3. If $\pi<\theta(t_f)<\frac{3\pi}{2}$, then the coin lands in the opposite orientation $\theta(t>t_f)=\pi$ (Tails).
4. If $\frac{3\pi}{2}< \theta(t_f)< 2\pi$, then the coin lands in its original orientation $\theta(t>t_f)=0$ (Heads).

This is basically saying that if the coin lands at an angle, gravity will apply a torque at the center of mass to pull the coin down to either one of our allowed values of $\theta$ so that $\bar{y}(t>t_f)=0$. 

So, it is possible to predict which side a coin will land on given some observables under certain ideal conditions.

**A Note about parameters in this case**: it doesn't appear that there are any parameters and that is because we are using the model to make predictions rather than fitting a model to data. Though we can think of $\omega_0$ as a parameter since experimentally we can adjust this quantity. Models like the on discussed above were derived based upon a series of assumptions and using mathematical logic. These kinds of models are called *ab initio* models or from *first principles* referring to how they are constructed. Often when constructing models, we don't have the luxury to construct them like this.

So, what are the pieces of the model we constructed?

|         Observables: $D_i\rightarrow C_i$          |                        Functions                      |      Parameters    |
|----------------------------------------------------|-------------------------------------------------------|--------------------|
|               $(r,g,t_f)\rightarrow 0$             | $0=r\omega_0t_f-\frac{1}{2}gt_f^2+r\sin(\omega_0t_f)$ |       $\omega_0$   |
|               $t_f\rightarrow\theta$               |               $\theta=\omega_0t_f$                    |       $\omega_0$   |
| $\theta\rightarrow\lbrace\text{H},\text{T}\rbrace$ |                   $c(\theta)$                         |                    |

### An Example Continued: A Regular Coin Toss

Imagine we do a regular coin flip (now there is no special equipment or environment). We now have a few more complications: air resistance is present, we have an inconsistent launch mechanism so we can't precisely and accurately control the applied torque, and the launching platform doesn't allow us accurately gauge the orientation. So, it will be much more difficult, if not impossible, to deterministically predict which side the coin will land on.  

Let's take a different route to try to describe the coin flip which starts with defining the space of all possible outcomes of the coin toss experiment (our observables). This is simple enough, the outcome space is just 

$$\Omega = \lbrace \text{H},\text{T} \rbrace$$

The next step is to define a random variable $X:\Omega\rightarrow\mathbb{R}$ which will map each outcome to a real number 

$$X(\omega):=\begin{cases}
0 \text{ if } \omega=\text{H} \\
1 \text{ if } \omega=\text{T}
\end{cases}$$

The actual number assigned to a given outcome isn't very important, but the construction of the probability of an event occurring is. For instance if we assume the coin is fair, then we know

$$P(X=0)=\frac{1}{2} \text{ and } P(X=1)=\frac{1}{2}$$. 

Furthermore, if we can come up with a probability distribution for a random variable, then we can also discuss concepts like the mean of a random variable

$$\mu(X) :=\sum\limits_{\omega\in\Omega}X(\omega)P(X(\omega))$$

Notice that so far we haven't actually tried to predict the outcome of a random variable. All we have done is construct functions which map the observables to other things like the probability  So thus far, we still don't have a model as we've defined it.

## Deterministic Models

The linear model presented above is an example of a deterministic model i.e given a quantity $x$, the model will give me a definite value of $y$. In such models, the $C_i$'s must be an $n$-tuple of observables. This is because deterministic models must make direct predictions given known values of the inputs. Basically, the whole point of forming deterministic models is two discover relationships between two or more observables.

## Probabilistic Models

The goal of constructing a probabilistic model is different from constructing a deterministic one: we often do this when constructing a deterministic model isn't feasible or just too much effort.