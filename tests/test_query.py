import unittest
from query import Query, QueryType
from variable import Variable


class TestQuery(unittest.TestCase):
    def setUp(self):
        # Define some Variable instances for testing
        self.Y = [Variable(name="Y")]
        self.T = [Variable(name="T")]
        self.X = [Variable(name="X")]
        self.S = [Variable(name="S")]
        self.M = [Variable(name="M")]
        self.Y_with_value = [Variable(name="Y", value=1)]
        self.T_with_value = [Variable(name="T", value=1)]

    def test_L1Conditional(self):
        query = Query.createL1Conditional(Y=self.Y, T=self.T)
        self.assertEqual(query.type, QueryType.L1_CONDITIONAL)
        self.assertEqual(str(query), "P(Y | T)")
        self.assertEqual(query.vars["Y"], self.Y)
        self.assertEqual(query.vars["T"], self.T)

    def test_L2ATE(self):
        query = Query.createL2ATE(Y=self.Y, T=self.T)
        self.assertEqual(query.type, QueryType.L2_ATE)
        expected_str = "E[Y | do(T=1)] - E[Y | do(T=0)]"
        self.assertEqual(str(query), expected_str)

    def test_L2CATE(self):
        query = Query.createL2CATE(Y=self.Y, T=self.T, X=self.X)
        self.assertEqual(query.type, QueryType.L2_CATE)
        expected_str = "E[Y | do(T), X]"
        self.assertEqual(str(query), expected_str)

    def test_L2ITE(self):
        query = Query.createL2ITE(Y=self.Y, T=self.T_with_value)
        self.assertEqual(query.type, QueryType.L2_ITE)
        expected_str = "Y(T=1) - Y(T=0)"
        self.assertEqual(str(query), expected_str)

    def test_L3CtfDE(self):
        query = Query.createL3CtfDE(Y=self.Y, S=self.S, M=self.M)
        self.assertEqual(query.type, QueryType.L3_CTF_DE)
        expected_str = "[Y(M_S, S') - Y(M_S', S')]"
        self.assertEqual(str(query), expected_str)

    def test_L3CtfIE(self):
        query = Query.createL3CtfIE(Y=self.Y, S=self.S, M=self.M)
        self.assertEqual(query.type, QueryType.L3_CTF_IE)
        expected_str = "[Y(M_S', S) - Y(M_S', S')]"
        self.assertEqual(str(query), expected_str)

    def test_L3CtfSE(self):
        query = Query.createL3CtfSE(Y=self.Y, S=self.S)
        self.assertEqual(query.type, QueryType.L3_CTF_SE)
        expected_str = "[Y(S) - Y(S')]"
        self.assertEqual(str(query), expected_str)

    def test_VariableStr(self):
        var = Variable(name="X")
        self.assertEqual(str(var), "X")
        var_with_value = Variable(name="X", value=5)
        self.assertEqual(str(var_with_value), "X=5")

    def test_UnknownQueryType(self):
        with self.assertRaises(ValueError):
            Query(QueryType(99), {})  # Invalid query type

    def test_VarsAssignment(self):
        vars_dict = {"Y": self.Y, "T": self.T}
        query = Query(QueryType.L1_CONDITIONAL, vars_dict)
        self.assertEqual(query.vars, vars_dict)

    def test_InvalidVariable(self):
        with self.assertRaises(TypeError):
            Variable(name=123)  # name should be a string

        with self.assertRaises(TypeError):
            Variable(name="A", value="A")  # type should be a string

    def test_QueryTypeEnum(self):
        self.assertEqual(QueryType.L1_CONDITIONAL.value, 1)
        self.assertEqual(QueryType.L3_CTF_SE.name, "L3_CTF_SE")

    def test_CreateMethods(self):
        # Test that create methods return instances of Query
        query = Query.createL1Conditional(Y=self.Y, T=self.T)
        self.assertIsInstance(query, Query)

    def test_StrMethodVariations(self):
        # Test __str__ with variables having values
        Y_with_value = [Variable(name="Y", value=1)]
        T_with_value = [Variable(name="T", value=0)]
        query = Query.createL1Conditional(Y=Y_with_value, T=T_with_value)
        self.assertEqual(str(query), "P(Y=1 | T=0)")

    def test_QueryVarsContent(self):
        # Ensure that the vars dictionary contains correct keys and values
        query = Query.createL2CATE(Y=self.Y, T=self.T, X=self.X)
        self.assertIn("Y", query.vars)
        self.assertIn("T", query.vars)
        self.assertIn("X", query.vars)
        self.assertEqual(query.vars["Y"], self.Y)
        self.assertEqual(query.vars["T"], self.T)
        self.assertEqual(query.vars["X"], self.X)


if __name__ == "__main__":
    unittest.main()
