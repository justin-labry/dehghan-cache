"""
Function for inheriting docstring. This is borrowed from icarus-sim ( https://icarus-sim.github.io/ ) authored by
Lorenzo Saino ( https://lorenzosaino.github.io/ )
"""


def inheritdoc(cls):
    """Decorator that inherits docstring from the overridden method of the
    superclass.

    Parameters
    ----------
    cls : Class
        The superclass from which the method docstring is inherit

    Notes
    -----
    This decorator requires to specify the superclass the contains the method
    (with the same name of the method to which this decorator is applied) whose
    docstring is to be replicated. It is possible to implement more complex
    decorators which identify the superclass automatically. There are examples
    available in the Web (e.g., http://code.activestate.com/recipes/576862/),
    however, the increased complexity leads to issues of interactions with
    other decorators.
    This implementation is simple, easy to understand and works well with
    Icarus code.
    """

    def _decorator(function):
        # This assignment is needed to maintain a reference to the superclass
        sup = cls
        name = function.__name__
        function.__doc__ = eval('sup.%s.__doc__' % name)
        return function
    return _decorator
