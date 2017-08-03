Welcome to the Titenic wiki!
1 Introduction
    1.1 Load and Check data

2. Data Mining
    2.1. Missing Value Treatment
    2.2. Outlier Treatment

3. Feature Engineering
   3.1 Passenger Name
   3.2 Identify Family Size 
   3.3 Introduce new variable
   3.4 Create Dummy Variable. 

4. Model
  4.1 Split into Train, Validation and Test sets
  4.2 Building the Model
  4.3 Predict on Validation Data-set
  4.4 Confusion Matrix
  4.5 ROC
  4.6 Prediction

 5 .Conclusion


1. 1.Introduction
   This is my first step at a Kaggle script. I have chosen to work with Titanic dataset . I will do data mining and Freature Engineering to find few independent variable.I will  use Logistic Regression to create a model predicting survival on the the Titanic. I am new to Machine Learning and hoping to learn a lot,So, feedback is very welcome.

1. Load and Check Data
#Package
library('ggplot2') # visualization
library('ggthemes') # visualization
ibrary('scales') # visualization
library(dplyr) # data manipulation
library(glmnet)#model creation
library(ROCR) #Roc curve

let’s read in and take a peek at the data.

**>train <- read.csv("..............\\train.csv", stringsAsFactors = F)**

**>test  <- read.csv(".................\\test.csv", stringsAsFactors = F)**

 #Cheack Data

**>str(train)**

data.frame':    891 obs. of  12 variables:
 $ PassengerId: int  1 2 3 4 5 6 7 8 9 10 ...
 $ Survived   : int  0 1 1 1 0 0 0 0 1 1 ...
 $ Pclass     : int  3 1 3 1 3 3 1 3 3 2 ...
 $ Name       : chr  "Braund, Mr. Owen Harris" "Cumings, Mrs. John Bradley (Florence Briggs Thayer)" "Heikkinen, Miss. Laina" "Futrelle, Mrs. Jacques Heath (Lily May Peel)" ...
 $ Sex        : chr  "male" "female" "female" "female" ...
 $ Age        : num  22 38 26 35 35 NA 54 2 27 14 ...
 $ SibSp      : int  1 1 0 1 0 0 0 3 0 1 ...
 $ Parch      : int  0 0 0 0 0 0 0 1 2 0 ...
 $ Ticket     : chr  "A/5 21171" "PC 17599" "STON/O2. 3101282" "113803" ...
 $ Fare       : num  7.25 71.28 7.92 53.1 8.05 ...
 $ Cabin      : chr  "" "C85" "" "C123" ...
 $ Embarked   : chr  "S" "C" "S" "S" ...

**>str(test)**

'data.frame':   418 obs. of  11 variables:
 $ PassengerId: int  892 893 894 895 896 897 898 899 900 901 ...
 $ Pclass     : int  3 3 2 3 3 3 3 2 3 3 ...
 $ Name       : chr  "Kelly, Mr. James" "Wilkes, Mrs. James (Ellen Needs)" "Myles, Mr. Thomas Francis" "Wirz, Mr. Albert" ...
 $ Sex        : chr  "male" "female" "male" "male" ...
 $ Age        : num  34.5 47 62 27 22 14 30 26 18 21 ...
 $ SibSp      : int  0 1 0 0 1 0 0 1 0 2 ...
 $ Parch      : int  0 0 0 0 1 0 0 1 0 0 ...
 $ Ticket     : chr  "330911" "363272" "240276" "315154" ...
 $ Fare       : num  7.83 7 9.69 8.66 12.29 ...
 $ Cabin      : chr  "" "" "" "" ...
 $ Embarked   : chr  "Q" "S" "Q" "S" ...

2.Data Mining

For the the Data mining we have to find summary of the data. So, we can find the mean , Median,Mode will hepl as fill missing value.

**>summary(train)**

PassengerId       Survived          Pclass          Name               Sex                 Age       
 Min.   :  1.0   Min.   :0.0000   Min.   :1.000   Length:891         Length:891         Min.   : 0.42  
 1st Qu.:223.5   1st Qu.:0.0000   1st Qu.:2.000   Class :character   Class :character   1st Qu.:20.12  
 Median :446.0   Median :0.0000   Median :3.000   Mode  :character   Mode  :character   Median :28.00  
 Mean   :446.0   Mean   :0.3838   Mean   :2.309                                         Mean   :29.70  
 3rd Qu.:668.5   3rd Qu.:1.0000   3rd Qu.:3.000                                         3rd Qu.:38.00  
 Max.   :891.0   Max.   :1.0000   Max.   :3.000                                         Max.   :80.00  
                                                                                        NA's   :177    
     SibSp           Parch           Ticket               Fare           Cabin          
 Min.   :0.000   Min.   :0.0000   Length:891         Min.   :  0.00   Length:891        
 1st Qu.:0.000   1st Qu.:0.0000   Class :character   1st Qu.:  7.91   Class :character  
 Median :0.000   Median :0.0000   Mode  :character   Median : 14.45   Mode  :character  
 Mean   :0.523   Mean   :0.3816                      Mean   : 32.20                     
 3rd Qu.:1.000   3rd Qu.:0.0000                      3rd Qu.: 31.00                     
 Max.   :8.000   Max.   :6.0000                      Max.   :512.33                     
                                                                                        
   Embarked        
 Length:891        
 Class :character  
 Mode  :character  

**>colSums(is.na(train))**

PassengerId    Survived      Pclass        Name         Sex         Age       SibSp       Parch 
          0           0           0           0           0         177           0           0 
     Ticket        Fare       Cabin    Embarked 
          0           0           0           0 


**>summary(test)**

  PassengerId         Pclass          Name               Sex                 Age            SibSp       
 Min.   : 892.0   Min.   :1.000        Length:418        Length:418    Min.   : 0.17   Min.   :0.0000  
 1st Qu.: 996.2   1st Qu.:1.000   Class :character   Class :character   1st  Qu.:21.00   1st Qu.:0.0000 
 Median :1100.5   Median :3.000  Mode  :character Mode  :character       Median :27.00   Median :0.0000  
 Mean   :1100.5   Mean   :2.266                                       Mean   :30.27   Mean   :0.4474  
 3rd Qu.:1204.8   3rd Qu.:3.000                                       3rd Qu.:39.00   3rd Qu.:1.0000  
 Max.   :1309.0   Max.   :3.000                                         Max.   :76.00        Max.   :8.0000  
                                                                                         NA's   :86                      
     Parch           Ticket               Fare            Cabin             Embarked        
 Min.   :0.0000   Length:418         Min.   :  0.000   Length:418         Length:418        
 1st Qu.:0.0000  Class :character   1st Qu.:  7.896   Class :character   Class :character  
 Median :0.0000  Mode  :character   Median : 14.454   Mode  :character   Mode  :character  
 Mean   :0.3923                                Mean   : 35.627                                        
 3rd Qu.:0.0000                             3rd Qu.: 31.500                                        
 Max.   :9.0000                            Max.   :512.329                                        
                                                  NA's   :1      


**>colSum(is.na(test))**

PassengerId      Pclass        Name         Sex         Age       SibSp       Parch      Ticket 
          0           0           0           0          86           0           0           0 
       Fare       Cabin    Embarked 
          1           0           0 

2.1 Missing Value Data


**> train$Age<- ifelse(is.na(train$Age),28,train$Age)**

**> train$Embarked<- ifelse(is.na(train$Embarked),"s",train$Embarked)**

**> test$Age<- ifelse(is.na(test$Age),27,test$Age)**

**> test$Fare<-ifelse(is.na(test$Fare),14.54,test$Fare)**

****> colSums(is.na(train))****

PassengerId    Survived      Pclass        Name         Sex         Age       SibSp       Parch 
          0           0           0           0           0           0           0           0 
     Ticket        Fare       Cabin    Embarked 
          0           0           0           0 

**> colSums(is.na(test))**

PassengerId      Pclass        Name         Sex         Age       SibSp       Parch      Ticket 
          0           0           0           0           0           0           0           0 
       Fare       Cabin    Embarked 
          0           0           0 

2.2 Outlier Tretment

**>quantile(train$Fare,c(0.10,0.20,0.30,0.40,0.50,0.70,0.80,0.90,0.95,0.99,0.999,1.0))**

     10%      20%      30%      40%      50%      70%      80%      90%      95%      99%    99.9% 
  7.5500   7.8542   8.0500  10.5000  14.4542  27.0000  39.6875  77.9583 112.0791 249.0062 512.3292 
    100% 
512.3292 

**> train$Fare_capped<-ifelse(train$Fare>249.0062,249.0062,train$Fare)**

**>quantile(test$Fare,c(0.10,0.20,0.30,0.40,0.50,0.70,0.80,0.90,0.95,0.99,0.999,1.0))**
      10%       20%       30%       40%       50%       70%       80%       90%       95%       99% 
  7.64376   7.79580   8.05000  11.34166  14.45420  26.55000  46.34000  79.20000 151.55000 262.37500 
    99.9%      100% 
408.35892 512.32920 

**> test$Fare_capped<-ifelse(test$Fare>262.37500,262.37500,test$Fare)**

**>full <- bind_rows(train, test) **

**> str(full)**

'data.frame':   1309 obs. of  13 variables:
 $ PassengerId: int  1 2 3 4 5 6 7 8 9 10 ...
 $ Survived   : int  0 1 1 1 0 0 0 0 1 1 ...
 $ Pclass     : int  3 1 3 1 3 3 1 3 3 2 ...
 $ Name       : chr  "Braund, Mr. Owen Harris" "Cumings, Mrs. John Bradley (Florence Briggs Thayer)" "Heikkinen, Miss. Laina" "Futrelle, Mrs. Jacques Heath (Lily May Peel)" ...
 $ Sex        : chr  "male" "female" "female" "female" ...
 $ Age        : num  22 38 26 35 35 28 54 2 27 14 ...
 $ SibSp      : int  1 1 0 1 0 0 0 3 0 1 ...
 $ Parch      : int  0 0 0 0 0 0 0 1 2 0 ...
 $ Ticket     : chr  "A/5 21171" "PC 17599" "STON/O2. 3101282" "113803" ...
 $ Fare       : num  7.25 71.28 7.92 53.1 8.05 ...
 $ Cabin      : chr  "" "C85" "" "C123" ...
 $ Embarked   : chr  "S" "C" "S" "S" ...
 $ Fare_capped: num  7.25 71.28 7.92 53.1 8.05 ...


3. Feature Engineering

Name variable catch my eyes, we can see the Name contain prefix, surname so we will break name into parts.

3.1 Passenger Names
# Grab title from passenger names

**>full$Title <- gsub('(.*, )|(\\..*)', '', full$Name)**

# Show title counts by sex

**>table(full$Sex, full$Title)**

  
  Capt Col Don Dona  Dr Jonkheer Lady Major Master Miss Mlle Mme  Mr Mrs  Ms Rev Sir the Countess
  female    0   0   0    1   1    0    1     0      0  260    2   1   0 197   2   0   0    1
  male      1   4   1    0   7    1    0     2     61    0    0   0 757   0   0   8   1     0

# Titles with very low cell counts to be combined to "rare" level

**>rare_title <- c('Dona', 'Lady', 'the Countess','Capt', 'Col', 'Don', **
                **'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer')**

# Also reassign mlle, ms, and mme accordingly

**>full$Title[full$Title == 'Mlle']        <- 'Miss' **

**>full$Title[full$Title == 'Ms']          <- 'Miss'**

**>full$Title[full$Title == 'Mme']         <- 'Mrs' **

**>full$Title[full$Title %in% rare_title]  <- 'Rare Title'**

# Show title counts by sex again

**>table(full$Sex, full$Title)**
        Master Miss  Mr Mrs Rare Title
  female    0  264   0  198      4
  male      6  0    757  0      25


3.2 Family Size

# Create a family size variable including the passenger themselves

**>full$Fsize <- full$SibSp + full$Parch + 1**

# Use ggplot2 to visualize the relationship between family size & survival

**>ggplot(full[1:891,], aes(x = Fsize, fill = factor(Survived))) +
  geom_bar(stat='count', position='dodge') +
  scale_x_continuous(breaks=c(1:11)) +
  labs(x = 'Family Size')**

 # Discrete family size

**>full$FsizeD[full$Fsize == 1] <- 'singleton'**

**>full$FsizeD[full$Fsize < 5 & full$Fsize > 1] <- 'small'**

**>full$FsizeD[full$Fsize > 4] <- 'large'**


## First we'll look at the relationship between age & survival

**>ggplot(full[1:891,], aes(Age, fill = factor(Survived))) + 
  geom_histogram()**


3.3 New Variable

 # Create the column child, and indicate whether child or adult

**>full$Child[full$Age < 18] <- 'Child'**

**>full$Child[full$Age >= 18] <- 'Adult'**

# Show counts

**>table(full$Child, full$Survived)**

              0   1
  Adult      497 281
  Child       52  61


# Adding Mother variable

**>full$Mother <- 'Not Mother'**

**>full$Mother[full$Sex == 'female' & full$Parch > 0 & full$Age > 18 & full$Title != 'Miss'] <- 'Mother'**

# Show counts

**>table(full$Mother, full$Survived)**

              0   1
  Mother      16  39
  Not Mother 533 303

# Finish by factorizing our two new factor variables

**>full$Child  <- factor(full$Child)**

**>full$Mother <- factor(full$Mother)**

3.4 Changing Categorical data into Numerical Data

#Changing Categorical data to Numerical Data

**>full$Sex_new<-ifelse(full$Sex=="male",1,0)**

**>full$Embarked_new<-ifelse(full$Embarked=="S",1,ifelse(full$Embarked=="c",2,3))**

**>full$Title_new<-ifelse(full$Title=="Mr",1,ifelse(full$Title=="Mrs",2,ifelse(full$Title=="Miss",3,4)))**

**>full$Child_new<-ifelse(full$Child=="Child",1,2)**

**>full$FsizeD_new<-ifelse(full$FsizeD=="small",1,ifelse(full$FsizeD=="large",2,3))**

**>full$Mother_new<-ifelse(full$Mother=="Mother",1,2)**

#deleting Categorical column 

**>full_1<-full[,-c(1,4,5,9,10,11,12,14,16,17,18)]**

3.5 Correlation Matrix

# Correlation Matrix

**>correlation1<-cor(full_1[1:891,],full_1[1:891,])**

**>correlation1**

 Survived      Pclass         Age       SibSp       Parch   Fare_capped       Fsize
Survived      1.00000000 -0.33848104 -0.06491042 -0.03532250  0.08162941  2.730081e-01  0.01663899
Pclass       -0.33848104  1.00000000 -0.33989833  0.08308136  0.01844267 -6.060501e-01  0.06599691
Age          -0.06491042 -0.33989833  1.00000000 -0.23329633 -0.17248195  1.035943e-01 -0.24561915
SibSp        -0.03532250  0.08308136 -0.23329633  1.00000000  0.41483770  1.928690e-01  0.89071167
Parch         0.08162941  0.01844267 -0.17248195  0.41483770  1.00000000  2.486234e-01  0.78311078
Fare_capped   0.27300812 -0.60605010  0.10359426  0.19286905  0.24862339  1.000000e+00  0.25602750
Fsize         0.01663899  0.06599691 -0.24561915  0.89071167  0.78311078  2.560275e-01  1.00000000
Sex_new      -0.54335138  0.13190049  0.08116254 -0.11463081 -0.24548896 -2.124924e-01 -0.20098844
Embarked_new  0.15566027 -0.08172024  0.01466521 -0.07094063 -0.06303617  1.607813e-01 -0.07997731
Title_new     0.43491204 -0.09910522 -0.28132194  0.29153017  0.29505561  1.733741e-01  0.34665575
Child_new    -0.12223897 -0.12562017  0.59514332 -0.32406846 -0.31766968  3.558988e-05 -0.38019217
FsizeD_new   -0.24971378  0.18505450  0.12549664 -0.41759380 -0.44374942 -2.907304e-01 -0.50710088
Mother_new   -0.17154472  0.04451061 -0.13515433 -0.01791818 -0.47475847 -1.129969e-01 -0.24942795
                 Sex_new Embarked_new   Title_new     Child_new  FsizeD_new  Mother_new
Survived     -0.54335138  0.155660273  0.43491204 -1.222390e-01 -0.24971378 -0.17154472
Pclass        0.13190049 -0.081720242 -0.09910522 -1.256202e-01  0.18505450  0.04451061
Age           0.08116254  0.014665211 -0.28132194  5.951433e-01  0.12549664 -0.13515433
SibSp        -0.11463081 -0.070940627  0.29153017 -3.240685e-01 -0.41759380 -0.01791818
Parch        -0.24548896 -0.063036169  0.29505561 -3.176697e-01 -0.44374942 -0.47475847
Fare_capped  -0.21249239  0.160781320  0.17337409  3.558988e-05 -0.29073043 -0.11299687
Fsize        -0.20098844 -0.079977308  0.34665575 -3.801922e-01 -0.50710088 -0.24942795
Sex_new       1.00000000 -0.125722012 -0.61400701  1.071498e-01  0.29308797  0.34769728
Embarked_new -0.12572201  1.000000000  0.11213324  2.452322e-03 -0.05401596  0.02340929
Title_new    -0.61400701  0.112133236  1.00000000 -4.250987e-01 -0.25679021 -0.05879673
Child_new     0.10714978  0.002452322 -0.42509873  1.000000e+00  0.24102029 -0.09775245
FsizeD_new    0.29308797 -0.054015964 -0.25679021  2.410203e-01  1.00000000  0.30326742
Mother_new    0.34769728  0.023409287 -0.05879673 -9.775245e-02  0.30326742  1.00000000

**>write.csv(correlation1,"correlation1.csv")**

   4.Model

4.1 Data split

Here i am dividing data first into test and train.
In train data we divided the data into two parts traning set and validation set.

# Split the data back into a train set and a test set

**>train <- full[1:891,]**

**>test <- full[892:1309,]**

# Divide Train data into Traing_data and Validation data.

**>set.seed(3)**

**>train_1 =  sample(1:nrow(train),nrow(train)*0.80)**

**>Validation = -train_1**

**>training_data = train[train_1,]**

**>testing_data = train[Validation,]**

4.2 Building Model

#Logistc Regression Model

**>logit1<- glm(Survived ~ Pclass + Age + SibSp + Parch + Fare_capped
 Fsize + Mother_new + Sex_new + Embarked_new + Title_new + Child_new + FsizeD_new, family = binomial("logit") ,data=training_data)**

**>summary(logit1)**

Call:
glm(formula = Survived ~ Pclass + Age + SibSp + Parch + Fare_capped + 
    Fsize + Mother_new + Sex_new + Embarked_new + Title_new + 
    Child_new + FsizeD_new, family = binomial("logit"), data = training_data)

Deviance Residuals: 
    Min       1Q   Median       3Q      Max  
-2.5619  -0.6064  -0.3995   0.5808   2.3834  

Coefficients: (1 not defined because of singularities)
              Estimate Std. Error z value Pr(>|z|)    
(Intercept)   6.893621   1.633123   4.221 2.43e-05 ***
Pclass       -0.906172   0.172468  -5.254 1.49e-07 ***
Age          -0.017185   0.010533  -1.632  0.10278    
SibSp        -0.489525   0.147171  -3.326  0.00088 ***
Parch        -0.374783   0.191780  -1.954  0.05067 .  
Fare_capped   0.002321   0.003460   0.671  0.50238    
Fsize               NA         NA      NA       NA    
Mother_new   -1.032743   0.589949  -1.751  0.08002 .  
Sex_new      -2.001374   0.280578  -7.133 9.82e-13 ***
Embarked_new  0.218091   0.115536   1.888  0.05907 .  
Title_new     0.422462   0.134317   3.145  0.00166 ** 
Child_new    -0.952695   0.453720  -2.100  0.03575 *  
FsizeD_new   -0.289586   0.135284  -2.141  0.03231 *  
---
Signif. codes:  0 ‘***’ 0.001 ‘**’ 0.01 ‘*’ 0.05 ‘.’ 0.1 ‘ ’ 1

(Dispersion parameter for binomial family taken to be 1)

    Null deviance: 940.00  on 711  degrees of freedom
Residual deviance: 611.54  on 700  degrees of freedom
AIC: 635.54

Number of Fisher Scoring iterations: 5

**> logit2<- glm(Survived ~ Pclass + Age + SibSp + Parch + Sex_new + Title_new +  FsizeD_new, family = binomial("logit") ,data=training_data)**

**> summary(logit2)**


Call:
glm(formula = Survived ~ Pclass + Age + SibSp + Parch + Sex_new + 
    Title_new + FsizeD_new, family = binomial("logit"), data = training_data)

Deviance Residuals: 
    Min       1Q   Median       3Q      Max  
-2.5510  -0.6241  -0.4240   0.6182   2.3930  

Coefficients:
             Estimate Std. Error z value Pr(>|z|)    
(Intercept)  3.925888   0.709301   5.535 3.11e-08 ***
Pclass      -0.965459   0.138222  -6.985 2.85e-12 ***
Age         -0.025910   0.008871  -2.921 0.003491 ** 
SibSp       -0.527092   0.141402  -3.728 0.000193 ***
Parch       -0.111848   0.137834  -0.811 0.417093    
Sex_new     -2.045543   0.254375  -8.041 8.88e-16 ***
Title_new    0.474025   0.122864   3.858 0.000114 ***
FsizeD_new  -0.365469   0.131165  -2.786 0.005331 ** 
---
Signif. codes:  0 ‘***’ 0.001 ‘**’ 0.01 ‘*’ 0.05 ‘.’ 0.1 ‘ ’ 1

(Dispersion parameter for binomial family taken to be 1)

    Null deviance: 940.00  on 711  degrees of freedom
Residual deviance: 621.87  on 704  degrees of freedom
AIC: 637.87

Number of Fisher Scoring iterations: 5


**>Predicted<- predict(logit2,testing_data, type="response")**

**>head(Predicted)**
       1                   3              4               8             9              11 
0.1333910              0.6564932      0.9226794        0.1550750     0.6479577      0.8112618 


**>Predicted_class<-ifelse(Predicted>= 0.5,1,0)**

**>head(Predicted_class)**

 2  3  5  9 10 13 
 1  1  0  1  1  0 

4.4. Confusion Matrix

#Confusion Matrix

**>table(Predicted= Predicted_class, Actual= testing_data$Survived)**

            Actual
Predicted       0  1
        0      88 20
        1      14 57


4.6 ROC 

ROC curve use to find relation between True rate positive and False Rate Positive.By the ROCR_Performance we can find the best cut off point or we can find the Threshold value.

#ROC

**>Titenic_ROC_pred= prediction(Predicted,testing_data$Survived)**

**>Titenic_RoCR_performance= performance(Titenic_ROC_pred,"tpr","fpr")**

#Roc curve

**>plot(Titenic_RoCR_performance,main="Roc Curve")

**>View(cbind.data.frame(Cutoff=Titenic_RoCR_performance@alpha.values[[1]],
                      **FPR = Titenic_RoCR_performance@x.values[[1]],
                      **TPR = Titenic_RoCR_performance@y.values[[1]]))**

**>Predicted_class1<-ifelse(Predicted>= 0.366,1,0)**

**>head(Predicted_class1)**

**>table(Predicted= Predicted_class1, Actual= testing_data$Survived)**

 2  3  5  9 10 13 
 1  1  0  1  1  0 

#confusion Matrix or Misclassification

**>table(Predicted= Predicted_class1, Actual= testing_data$Survived)**

              Actual
Predicted      0  1
        0      78 13
        1      24 64

4.7 Prediction

**> Predicted_test<- predict(logit2,test, type="response")**

**> head(Predicted_test)**

       892           893              894               895             896              897 
    0.07362306   0.46685196     0.09284362          0.08802472      0.59943790       0.11908113 

**> Predicted_class_test<-ifelse(Predicted_test>= 0.366,1,0)**

**> head(Predicted_class_test)**

 892  893  894  895  896   897 
  0    1     0   0    1     0 

**>write.csv(Predicted_class_test,"Predicted_test.csv")**

5.Conclusion :
This is my first participation in the Kaggle. If you like my model then please give me a feedback it's really means a lot.

