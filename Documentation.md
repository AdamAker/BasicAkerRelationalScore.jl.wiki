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

As a reminder here is a table describing what dataDict contains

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

1. First, this function takes a **`dataDict`** as its argument which we've already talked about. 

## calcSelfBARS(selfBARSDict)

## calcBARS(BARSDict, selfBARSDict, acceptance)

## plotTREE(BARSDict)

## bars(dataFrame)