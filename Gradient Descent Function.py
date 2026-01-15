from numpy import asarray
from numpy import arange
from numpy.random import rand
from matplotlib import pyplot

def objective(x):
	return x**2
def derivative(x):
	return 2*x
def griadient_descent(objective, derivative, bounds, n_iter, step_size):
	solutions, score = list(), list()
	solution= bounds[:,0]+rand(len(bounds)) * (bounds[:,1]-bounds[:,0])
	for i in range(n_iter):
		gradient=derivative(solution)
		solution=solution-step_size*gradient
		solution_eval=objective(solution)
		solutions.append(solution)
		score.append(solution_eval)
		print('>%d f(%s) = %.5f',i.solution,solution_eval)
		return [solutions,score]
bounds=asarray([[-10,10]])
n_iter=100
step_size=0.1
solutions,score=griadient_descent(objective,derivative,bounds,n_iter,step_size)
pyplot.plot(score)
pyplot.xlabel('Iterations')
pyplot.ylabel('Score')
pyplot.show()
    
    