# Assignment 1: Ensemble Methods

library(randomForest)
# Experiment 1: Classification using x1 < x2

# Generate training data
x1 <- runif(100)
x2 <- runif(100)

trdata <- cbind(x1, x2)

y <- as.numeric(x1 < x2)
trlabels <- as.factor(y)

# Check training data
head(trdata)
table(trlabels)
dim(trdata)
plot(x1, x2,
     col = as.numeric(trlabels),
     pch = 19,
     main = "Experiment 1: Training Data",
     xlab = "X1",
     ylab = "X2")

abline(a = 0, b = 1, lty = 2)
# Generate fixed test dataset

set.seed(1234)

x1 <- runif(1000)
x2 <- runif(1000)

tedata <- cbind(x1, x2)

y <- as.numeric(x1 < x2)
telabels <- as.factor(y)

# Check test dataset
dim(tedata)
table(telabels)

# Visualise test dataset
plot(x1, x2,
     col = as.numeric(telabels),
     pch = 19,
     main = "Experiment 1: Test Data",
     xlab = "X1",
     ylab = "X2")

abline(a = 0, b = 1, lty = 2)

# Random forest with 1 tree
rf1 <- randomForest(trdata, trlabels,
                    ntree = 1,
                    nodesize = 25,
                    keep.forest = TRUE)

# Random forest with 10 trees
rf10 <- randomForest(trdata, trlabels,
                     ntree = 10,
                     nodesize = 25,
                     keep.forest = TRUE)

# Random forest with 100 trees
rf100 <- randomForest(trdata, trlabels,
                      ntree = 100,
                      nodesize = 25,
                      keep.forest = TRUE)

# Predict test labels
pred1 <- predict(rf1, tedata)
pred10 <- predict(rf10, tedata)
pred100 <- predict(rf100, tedata)

# Calculate misclassification errors
error1 <- mean(pred1 != telabels)
error10 <- mean(pred10 != telabels)
error100 <- mean(pred100 != telabels)

# Display results
error1
error10
error100

# Repeat Experiment 1 for 1000 training datasets

set.seed(12345)

n_rep <- 1000
tree_counts <- c(1, 10, 100)

# Store misclassification errors
errors_exp1 <- matrix(nrow = n_rep, ncol = 3)

colnames(errors_exp1) <- c("1_tree", "10_trees", "100_trees")

for (i in 1:n_rep) {
  
  # Generate a new training dataset
  x1 <- runif(100)
  x2 <- runif(100)
  
  trdata <- cbind(x1, x2)
  trlabels <- as.factor(as.numeric(x1 < x2))
  
  for (j in 1:length(tree_counts)) {
    
    # Train random forest
    rf <- randomForest(
      trdata, trlabels,
      ntree = tree_counts[j],
      nodesize = 25,
      keep.forest = TRUE
    )
    
    # Predict using the fixed test dataset
    pred <- predict(rf, tedata)
    
    # Store misclassification error
    errors_exp1[i, j] <- mean(pred != telabels)
  }
}
# Calculate mean and variance of errors

results_exp1 <- data.frame(
  Trees = tree_counts,
  Mean_Error = colMeans(errors_exp1),
  Variance_Error = apply(errors_exp1, 2, var)
)

print(results_exp1)

# Experiment 2: Classification using x1 < 0.5

# Generate fixed test dataset
set.seed(1234)

x1 <- runif(1000)
x2 <- runif(1000)

tedata2 <- cbind(x1, x2)
telabels2 <- as.factor(as.numeric(x1 < 0.5))

# Visualise test dataset
plot(x1, x2,
     col = as.numeric(telabels2),
     pch = 19,
     main = "Experiment 2: Test Data",
     xlab = "X1",
     ylab = "X2")

abline(v = 0.5, lty = 2)

# Repeat Experiment 2 for 1000 training datasets

set.seed(12345)

errors_exp2 <- matrix(nrow = n_rep, ncol = 3)

colnames(errors_exp2) <- c("1_tree", "10_trees", "100_trees")

for (i in 1:n_rep) {
  
  # Generate training dataset
  x1 <- runif(100)
  x2 <- runif(100)
  
  trdata <- cbind(x1, x2)
  trlabels <- as.factor(as.numeric(x1 < 0.5))
  
  for (j in 1:length(tree_counts)) {
    
    # Train random forest
    rf <- randomForest(
      trdata, trlabels,
      ntree = tree_counts[j],
      nodesize = 25,
      keep.forest = TRUE
    )
    
    # Predict test labels
    pred <- predict(rf, tedata2)
    
    # Store misclassification error
    errors_exp2[i, j] <- mean(pred != telabels2)
  }
}

# Calculate mean and variance of errors

results_exp2 <- data.frame(
  Trees = tree_counts,
  Mean_Error = colMeans(errors_exp2),
  Variance_Error = apply(errors_exp2, 2, var)
)

print(results_exp2)

# Experiment 3: Four-quadrant classification

# Generate fixed test dataset
set.seed(1234)

x1 <- runif(1000)
x2 <- runif(1000)

tedata3 <- cbind(x1, x2)

telabels3 <- as.factor(as.numeric(
  (x1 < 0.5 & x2 < 0.5) |
    (x1 > 0.5 & x2 > 0.5)
))

# Visualise test dataset
plot(x1, x2,
     col = as.numeric(telabels3),
     pch = 19,
     main = "Experiment 3: Test Data",
     xlab = "X1",
     ylab = "X2")

abline(v = 0.5, h = 0.5, lty = 2)

# Repeat Experiment 3 for 1000 training datasets

set.seed(12345)

errors_exp3 <- matrix(nrow = n_rep, ncol = 3)

colnames(errors_exp3) <- c("1_tree", "10_trees", "100_trees")

for (i in 1:n_rep) {
  
  # Generate training dataset
  x1 <- runif(100)
  x2 <- runif(100)
  
  trdata <- cbind(x1, x2)
  
  trlabels <- as.factor(as.numeric(
    (x1 < 0.5 & x2 < 0.5) |
      (x1 > 0.5 & x2 > 0.5)
  ))
  
  for (j in 1:length(tree_counts)) {
    
    # Train random forest
    rf <- randomForest(
      trdata, trlabels,
      ntree = tree_counts[j],
      nodesize = 12,
      keep.forest = TRUE
    )
    
    # Predict test labels
    pred <- predict(rf, tedata3)
    
    # Store misclassification error
    errors_exp3[i, j] <- mean(pred != telabels3)
  }
}
# Calculate mean and variance of errors

results_exp3 <- data.frame(
  Trees = tree_counts,
  Mean_Error = colMeans(errors_exp3),
  Variance_Error = apply(errors_exp3, 2, var)
)

print(results_exp3)

# Combine results from all three experiments

combined_results <- rbind(
  data.frame(Experiment = "Experiment 1", results_exp1),
  data.frame(Experiment = "Experiment 2", results_exp2),
  data.frame(Experiment = "Experiment 3", results_exp3)
)

rownames(combined_results) <- NULL

print(combined_results)
#  comparison plots for the report

png("Assignment1_Comparison.png",
    width = 1800, height = 900, res = 150)

par(mfrow = c(1, 2),
    mar = c(7, 4.5, 3, 1))

# Mean misclassification error
matplot(
  tree_counts,
  cbind(results_exp1$Mean_Error,
        results_exp2$Mean_Error,
        results_exp3$Mean_Error),
  type = "b",
  log = "x",
  pch = c(16, 17, 15),
  lty = 1,
  lwd = 2,
  col = c("blue", "red", "darkgreen"),
  xaxt = "n",
  xlab = "Number of Trees",
  ylab = "Mean Error",
  main = "Mean Misclassification Error"
)

axis(1, at = tree_counts)

legend("bottom",
       inset = c(0, -0.35),
       legend = c("Experiment 1", "Experiment 2", "Experiment 3"),
       col = c("blue", "red", "darkgreen"),
       pch = c(16, 17, 15),
       lty = 1,
       horiz = TRUE,
       xpd = NA,
       bty = "n",
       cex = 0.8)

# Variance of misclassification error
matplot(
  tree_counts,
  cbind(results_exp1$Variance_Error,
        results_exp2$Variance_Error,
        results_exp3$Variance_Error),
  type = "b",
  log = "x",
  pch = c(16, 17, 15),
  lty = 1,
  lwd = 2,
  col = c("blue", "red", "darkgreen"),
  xaxt = "n",
  xlab = "Number of Trees",
  ylab = "Variance",
  main = "Variance of Error"
)

axis(1, at = tree_counts)

legend("bottom",
       inset = c(0, -0.35),
       legend = c("Experiment 1", "Experiment 2", "Experiment 3"),
       col = c("blue", "red", "darkgreen"),
       pch = c(16, 17, 15),
       lty = 1,
       horiz = TRUE,
       xpd = NA,
       bty = "n",
       cex = 0.8)

dev.off()
# Save classification plots for all three experiments

png("Assignment1_Datasets.png",
    width = 1800, height = 650, res = 150)

par(mfrow = c(1, 3),
    mar = c(4, 4, 3, 1))

# Experiment 1
plot(tedata[, 1], tedata[, 2],
     col = as.numeric(telabels),
     pch = 19, cex = 0.6,
     main = "Experiment 1",
     xlab = "X1", ylab = "X2")

abline(a = 0, b = 1, lty = 2)

# Experiment 2
plot(tedata2[, 1], tedata2[, 2],
     col = as.numeric(telabels2),
     pch = 19, cex = 0.6,
     main = "Experiment 2",
     xlab = "X1", ylab = "X2")

abline(v = 0.5, lty = 2)

# Experiment 3
plot(tedata3[, 1], tedata3[, 2],
     col = as.numeric(telabels3),
     pch = 19, cex = 0.6,
     main = "Experiment 3",
     xlab = "X1", ylab = "X2")

abline(v = 0.5, h = 0.5, lty = 2)

dev.off()