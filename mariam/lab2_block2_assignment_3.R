library(mvtnorm)
set.seed(123)
N=300 # number of training points
M=3000 # number of test points
D=2 # number of dimensions
tr <- matrix(nrow=N, ncol=D+1) # training data
te <- matrix(nrow=M, ncol=D+1) # test data
B <- 10 # number of bootstrap samples
pte <- matrix(nrow=M,ncol=B) # class predictions for the test data from
# the individual predictors
# producing the training data
mu1<-c(0,0)
Sigma1 <- matrix(c(5,1,1,5),D,D)
dat1<-rmvnorm(n = 1100, mu1, Sigma1)
mu2<-c(4,6)
Sigma2 <- matrix(c(5,-1,-1,5),D,D)
dat2<-rmvnorm(n = 1100, mu2, Sigma2)
mu3<-c(7,2)
Sigma3 <- matrix(c(3,2,2,3),D,D)
dat3<-rmvnorm(n = 1100, mu3, Sigma3)
plot(dat1,xlim=c(-10,15),ylim=c(-10,15))
points(dat2,col="red")
points(dat3,col="blue")
tr[1:100,]<-c(dat1[1:100,],rep(1,100))
tr[101:200,]<-c(dat2[1:100,],rep(2,100))
tr[201:300,]<-c(dat3[1:100,],rep(3,100))
te[1:1000,]<-c(dat1[101:1100,],rep(1,1000))
te[1001:2000,]<-c(dat2[101:1100,],rep(2,1000))
te[2001:3000,]<-c(dat3[101:1100,],rep(3,1000))
K=3 # number of classes
pi <- vector(length=K) # mixing coefficients
mu <- matrix(nrow=K, ncol=D) # class conditional means
Sigma <- array(dim=c(D,D,K)) # class conditional covariances
p <- matrix(nrow=M, ncol=K) # posterior class probabilities


# Function to estimate the Gaussian generative model
estimate_model <- function(data, K = 3, D = 2) {
  
  pi <- numeric(K)
  mu <- matrix(NA, nrow = K, ncol = D)
  Sigma <- array(NA, dim = c(D, D, K))
  
  for (j in 1:K) {
    
    # Observations belonging to class j
    x_j <- data[data[, D + 1] == j, 1:D, drop = FALSE]
    
    # Estimate class prior
    pi[j] <- nrow(x_j) / nrow(data)
    
    # Estimate class-conditional mean
    mu[j, ] <- colMeans(x_j)
    
    # Estimate class-conditional covariance
    Sigma[, , j] <- cov(x_j)
  }
  
  return(list(pi = pi, mu = mu, Sigma = Sigma))
}


# Function to predict class labels
predict_model <- function(data, model, K = 3, D = 2) {
  
  M <- nrow(data)
  p <- matrix(NA, nrow = M, ncol = K)
  
  for (j in 1:K) {
    
    # Calculate class-conditional density
    p[, j] <- model$pi[j] *
      dmvnorm(data[, 1:D],
              mean = model$mu[j, ],
              sigma = model$Sigma[, , j])
  }
  
  # Predict the class with the highest posterior probability
  predictions <- max.col(p)
  
  return(predictions)
}


# Estimate model using the original training data
model <- estimate_model(tr)

# Predict test labels
predictions <- predict_model(te, model)

# Calculate test error rate
test_error <- mean(predictions != te[, 3])

cat("Task 1 - Test error rate:", test_error, "\n")
cat("Task 1 - Test error percentage:", test_error * 100, "%\n")



# Function to calculate the majority vote
getmode <- function(v) {
  uniqv <- unique(v)
  uniqv[which.max(tabulate(match(v, uniqv)))]
}

# Number of bootstrap samples
B <- 10

# Matrix to store predictions from each model
pte <- matrix(NA, nrow = M, ncol = B)

# Bagging
for (b in 1:B) {
  
  # Draw a bootstrap sample of size N with replacement
  boot_indices <- sample(1:N, size = N, replace = TRUE)
  boot_data <- tr[boot_indices, ]
  
  # Estimate Gaussian model using bootstrap sample
  boot_model <- estimate_model(boot_data)
  
  # Predict test observations
  pte[, b] <- predict_model(te, boot_model)
}

# Majority voting for each test observation
bagging_predictions <- apply(pte, 1, getmode)

# Calculate test error rate
bagging_error <- mean(bagging_predictions != te[, 3])

cat("Task 2 - Bagging test error rate:", bagging_error, "\n")
cat("Task 2 - Bagging test error percentage:",
    bagging_error * 100, "%\n")



# Compare test error rates
results <- data.frame(
  Model = c("Individual Gaussian classifier", "Bagging"),
  Test_Error = c(test_error, bagging_error),
  Test_Error_Percentage = c(test_error, bagging_error) * 100
)

print(results)
