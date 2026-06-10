from bayes_opt import BayesianOptimization

def main():
    def bayesian_obj_function(x,y) -> float:
        return 2*x**2 + 3*y**2
        
    # Bounded region of parameter space
    pbounds = {'x': (0, 2), 'y': (-3, 3)}

    # Create and run BayesianOptimization
    bo = BayesianOptimization(
        f=bayesian_obj_function,
        pbounds=pbounds,
        verbose=0,
        random_state=42,
    )
    
    # Maximize acquisition function
    bo.maximize(init_points= 5, n_iter= 10)
    
    for res in bo.res:
        print(res)

    # Extract best result
    best_params = bo.max['params']
    best_target = bo.max['target']
    
    print(best_params)
    print(best_target)

if __name__ == "__main__":
    main()