# BARS.jl Functions

This page is for documentation for the functions in BARS. It also provides a walkthrough for how the BARS algorithm works between a single feature and a single target. The first task is to make a data structure which neatly packages all the pieces we'll need to make both the smart and naive model. We'll call this data structure **dataDict**.

## `makeDataDict(dataFrame, testTrainSplit)`

1. This function takes a **`dataframe`** with 2 columns of data and extracts them into arrays. The first column contains the **feature** and the second column contains the **target**.

```
targets, features = dataFrame[:,2], dataFrame[:,1]
features = hcat(features)
```

2. Next the median value for both the feature and the target are calculated

```
medianValueFeat = median(dataFrame[:,1])
medianValueTar = median(dataFrame[:,2])
```

3. Then we split the the data up according to **`testTrainSplit`** which is the ratio of training data that we want to use when building our decision tree i.e if `testTrainSplit=0.8` then 80% of the data will be used for training and 20% will be used for testing.

`train, test = partition(dataFrame, testTrainSplit,rng=Random.GLOBAL_RNG,shuffle=true)`

`train` is an array containing the training and data and `test` is an array containing the testing data.

4. After we've split up the data, we'll put it in a convenient form to plot with `plotTREE` later on

 ```
trainData = [ train[:,1] train[:,2] ]
testData = [ test[:,1] test[:,2] ]

trainFeatures = trainData[:,1]
trainTargets = trainData[:,2]

testFeatures = testData[:,1]
testTargets = testData[:,2]
```

5. Finally we make **`dataDict`** whixh we'll end up outputing 

``` 
dataDict = Dict(:targets => targets,
                :features => features,
                :featurename => propertynames(dataFrame)[featureCol],
                :targetname => propertynames(dataFrame)[targetCol],
                :mediantarget => medianValueTar,
                :medianfeature => medianValueFeat,
                :traindata => trainData,
                :testdata => testData,
                :trainfeatures => trainFeatures,
                :traintargets => trainTargets,
                :testfeatures => testFeatures,
                :testtargets => testTargets)
```

As a reminder here is a table describing what **`dataDict`** contains

|    Key Name   |                          Description                          |
|---------------|---------------------------------------------------------------|
| :targets      | array containing all the measurements of the target           |
| :features     | array containing all the measurements of the feature          |
| :featurename  | the name of the feature                                       |
| :targetname   | the name of target                                            |
| :mediantarget | the median of the target measurements                         |
| :medianfeature| the median of the feature measurements                        |
| :traindata    | all of the training data grouped into tuples (feature, target)|
| :testdata     | all of the testing data grouped into tuples (feature,target)  |
| :trainfeatures| array containing just the training measurements of features   |
| :traintargets | array containing just the training measurements of targets    |
| :testfeatures | array containing just the testing measurements of features    |
| :testtargets  | array containing just the testing measurements of targets     |

<span style="color:red">**Note:** This function splits up the data into testing and training, so **DON'T** use this function if you want to use cross-validation when building the tree models later on!</span>

## `makeDataDict(dataFrame)`

1. This function takes a **`dataframe`** with 2 columns of data and extracts them into arrays. The first column contains the **feature** and the second column contains the **target**.

```
targets, features = dataFrame[:,2], dataFrame[:,1]
features = hcat(features)
```

2. Next the median value for both the feature and the target are calculated

```
medianValueFeat = median(dataFrame[:,1])
medianValueTar = median(dataFrame[:,2])
```

3. Finally we make **`dataDict`** whixh we'll end up outputing 

``` 
dataDict = Dict(:targets => targets,
                :features => features,
                :featurename => propertynames(dataFrame)[featureCol],
                :targetname => propertynames(dataFrame)[targetCol],
                :mediantarget => medianValueTar,
                :medianfeature => medianValueFeat)
```

As a reminder here is a table describing what dataDict contains

|    Key Name   |                          Description                          |
|---------------|---------------------------------------------------------------|
| :targets      | array containing all the measurements of the target           |
| :features     | array containing all the measurements of the feature          |
| :featurename  | the name of the feature                                       |
| :targetname   | the name of target                                            |
| :mediantarget | the median of the target measurements                         |
| :medianfeature| the median of the feature measurements                        |

<span style="color:red">**Note:** This function doesn't split the data up into training and testing sets. Make sure to use this function if you want to use cross-validation when building the tree models later on!</span>

## `makeBARSDict(dataDict)`

The next data structure that we want to make involves the quantities associated with both the smart and naive models.

1. First, this function takes a **`dataDict`** as its argument. Depending on whether or not the data is split into training and testing data, the tree model will be formed diff.

` if haskey(dataDict, :trainfeatures) `

is only true when the data is split which executes the following code:

```
 trainFeatures = table(reshape(dataDict[:trainfeatures], length(dataDict[:trainfeatures]),1))
 features = table(reshape(dataDict[:features], length(dataDict[:features]),1))
 trainTargets = dataDict[:traintargets]
 targets = dataDict[:targets]
```

which just loads the data from `dataDict` into the variables.

2. Next, we want to setup the tree model that we'll use as our smart model

```

Tree = @MLJ.load DecisionTreeRegressor pkg=DecisionTree verbosity=0;
tree = Tree()

r1 = range(tree, :merge_purity_threshold, lower=0.001, upper=1.0, scale=:log);
self_tuning_tree = TunedModel(model=tree,
			      tuning=Grid(resolution=10),
			      range=r1,
			      measure=mae);

```
This sets the tree up to not use cross validation.

3. Next up is to train the tree model which the following code does

```
mach = machine(self_tuning_tree, trainFeatures, trainTargets);

MLJ.fit!(mach, verbosity=2)

```
the tree setup is stored into a machine called `mach` and then we fit the tree model to the training data using `MLJ.fit!(mach,verbosity=2)`

4. Next, apply the tree model to the feature data to predict what the target data should be. This is the **smart model** and it gives the `smartPredictions`. So if all goes well, it will do better than our naive model

```
smartPredictions = MLJ.predict(mach,features)
```

5. Next, search for the decision tree splits: this is to be able to make a nice plot showing how well the tree model did.

```
splits = []
searchFields(splits,:featval,fitted_params(mach)[2].tree.node)
```
`searchFields` is a recursive search function which looks the key `:fieldval` in the struct `fitted_params(mach)[2].tree.node`. `:fieldval` is a key where a split is stored. 

6. Now, make the naive predictions which just predicts the median of the target data independent of the feature data.

```
naivePredictions = []
for i∈1:length(dataDict[:targets])
    push!(naivePredictions, dataDict[:mediantarget])
end
```

7. Now, calculate the mean absolute error of both the smart and naive models

```
naiveMAE = calcMAE(dataDict[:targets],naivePredictions)

smartMAE = calcMAE(dataDict[:targets],smartPredictions)
```
8. Then calculate the $R^2$ value for the tree model

```
SS_Res = sum((targets-smartPredictions).^2)
SS_Tot = sum((targets.-mean(targets)).^2)
R² = 1-SS_Res/SS_Tot

```

9. Finally, we can form and output `BARSDict`

```
BARSDict = Dict(:R² => R²,
                :smartMAE => smartMAE,
                :naiveMAE => naiveMAE,
                :naivepredictions => naivePredictions,
                :smartpredictions => smartPredictions,
                :treesplits => splits,
                :data => dataDict)
```
So, here's **`BARSDict`** 

|    Key Name       |                          Description                      |
|-------------------|-----------------------------------------------------------|
| :smartMAE         | mean absolute error of the smart (tree) model             |
| :naiveMAE         | mean absolute error of the naive model                    |
| :naivepredictions | an array only containing the median of the targets        |   
| :smartpredictions | an array containing the values predicted by the tree model|
| :treesplits       | array containing the values where the tree splits are     |
| :dataDict         | dictionary containing all the info of `dataDict`          |

If ` if haskey(dataDict, :trainfeatures) ` is false, then the only change is in steps 2 and 3

2. Next, we want to setup the tree model that we'll use as our smart model

```

Tree = @MLJ.load DecisionTreeRegressor pkg=DecisionTree verbosity=0;
tree = Tree()

r1 = range(tree, :merge_purity_threshold, lower=0.001, upper=1.0, scale=:log);
self_tuning_tree = TunedModel(model=tree,
                              resampling=CV(nfolds=6,rng=Random.GLOBAL_RNG,shuffle=true),
			      tuning=Grid(resolution=10),
			      range=r1,
			      measure=mae);

```
**Note:** the difference in the code is that `TunedModel`'s second argument is now `resampling=CV(nfolds=6,rng=Random.GLOBAL_RNG,shuffle=true)` this performs the cross validation so there is no need to explicitly do a test train split.

3. Next up is to train the tree model which the following code does

```
mach = machine(self_tuning_tree, features, targets);

MLJ.fit!(mach, verbosity=2)

```
the tree setup is stored into a machine called `mach` and then we fit the tree model to the training data using `MLJ.fit!(mach,verbosity=2)`

**Note:** the difference in the code is that the machine now takes `features` and `targets` instead of a training set of each.

## calcSelfBARS(selfBARSDict)

Now its time to calculate the BARS of a feature with itself which by definition should be 1.

1. First, calculate $r_0$ which is the shift of the Gaussian

```
smartMAE = selfBARSDict[:smartMAE]
naiveMAE = selfBARSDict[:naiveMAE]

r₀ = naiveMAE/smartMAE
```
2. Finally, if the smart model does worse than the naive model (i.e `smartMAE>naiveMAE`), then the BARS is undefined. This makes sense because if for some reason the decision can't identify the identity function reasonable well, then it probably doesn't have a chance at identifying more complicated functions. Now, if the smart model does do better than the naive model (i.e `smartMAE<=naiveMAE`), then BARS is defined to be 1. This normalizes the score so that the best possible chance to identify a function is in the case that the function is the identity. BARS is then stored in `selfBARSDict` with the key `:selfBARS` and output.

```
selfBARSDict[:r₀] = r₀
if smartMAE>naiveMAE
   BARS = NaN
else
   BARS = 1.0
end

selfBARSDict[:selfBARS] = BARS

```

Here's **`selfBARSDict`**

|    Key Name       |                          Description                      |
|-------------------|-----------------------------------------------------------|
| :smartMAE         | mean absolute error of the smart (tree) model             |
| :naiveMAE         | mean absolute error of the naive model                    |
| :naivepredictions | an array only containing the median of the targets        |   
| :smartpredictions | an array containing the values predicted by the tree model|
| :treesplits       | array containing the values where the tree splits are     |
| :dataDict         | dictionary containing all the info of `dataDict`          |
| :selfBARS         | self Basic Aker Relational Score                          |
| :r₀               | ratio of smart to naive MAE of a feature with itself      |

## calcBARS(BARSDict, selfBARSDict, acceptance)

Most of the code here is the same as `calcSelfBARS()`, but there are some differences. Instead of just assigning BARS a value of $0$ or $1$, here we're actually plugging in for $r$ (the ratio of smartMAE to naiveMAE) into 

$$BARS(r,r_0;\alpha)=exp.(-(r-r₀).^2/α^2)$$


1. First we import data from both the BARSDict and selfBARSDict
```
function calcBARS(BARSDict,selfBARSDict, acceptance)

    smartMAE = BARSDict[:smartMAE]
    naiveMAE = BARSDict[:naiveMAE]
    α=acceptance 
    R² = BARSDict[:R²]
    r = (smartMAE)/(naiveMAE)
    r₀= selfBARSDict[:r₀]
```

2. We're adding in a safeguard condition that if $R^2<0$ or $R^2>1$, then there is some issue which warrants further investigation.

``` 
    if R² < 0 || R² > 1
        BARS = 0
    else
        BARS = exp.(-(r-r₀).^2/α^2)
    end
```
3. We store $BARS$, $r$, $r_{0}$, and $\alpha$ into BARSDict with the relevant keys. Finally we return BARSDict
```
    BARSDict[:BARS] = BARS
    BARSDict[:r] = r
    BARSDict[:r₀] = r₀
    BARSDict[:α] = α

    return BARSDict
end
```
Now this is the altered **`BARSDict`** with a few new keys...

|    Key Name       |                          Description                      |
|-------------------|-----------------------------------------------------------|
| :smartMAE         | mean absolute error of the smart (tree) model             |
| :naiveMAE         | mean absolute error of the naive model                    |
| :naivepredictions | an array only containing the median of the targets        |   
| :smartpredictions | an array containing the values predicted by the tree model|
| :treesplits       | array containing the values where the tree splits are     |
| :dataDict         | dictionary containing all the info of `dataDict`          |
| :BARS             | Basic Aker Relational Score                               |
| :r                | ratio of smart to naive Mean Absolute Error (MAE)         |
| :r₀               | ratio of smart to naive MAE of a feature with itself      |
| :α                | the acceptance                                            |

## plotTREE(BARSDict)

This produces the plot that you can use to judge how well a particular decision tree fit a feature-target pair.

## selfBars(BARSDict,acceptance)

This is a function which gives will give a selfBARSDict for a given feature. This should be run before the `bars` function listed immediately after this function. The main purpose of this function is to wrap up all of the tasks associated with making a selfBARSDict into a single function.

```
function selfBars(dataFrame,acceptance)

    selfDataFrame = DataFrame()

    selfDataFrame[:,propertynames(dataFrame)[1]] = dataFrame[:,propertynames(dataFrame)[1]]

    selfdataDict = makeDataDict(selfDataFrame)

    selfBARSDict = makeBARSDict(selfdataDict)

    selfBARSDict = calcSelfBARS(selfBARSDict)

    return selfBARSDict

end
```

## bars(dataFrame,selfBARSDict,acceptance)

This is a function which will give a BARSDict for a given feature-target pair. The main purpose of this function is to wrap up all of the tasks associated with making a BARSDict into a single function.

```
function bars(dataFrame,selfBARSDict,acceptance)

    dataDict = makeDataDict(dataFrame)

    BARSDict = makeBARSDict(dataDict)

    BARSDict = calcBARS(BARSDict,selfBARSDict, acceptance)

    return BARSDict

end
```

# pBARS.jl Functions



# modelVariables.jl Functions


