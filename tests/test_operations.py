"""
This script contains tests for operations:

    * TestPermute
    * TestTensorOps
    * TestSplitSVD
    * TestSplitSVDR
    * TestSplitQR
    * TestSplitRQ
    * TestSVD
    * TestSVDR
    * TestQR
    * TestRQ
    * TestContractEdge
    * TestContractBetween
    * TestContractKeepRescale
    * TestMergeSplitEdge
    * TestStackUnbind
    * TestEinsum
    * TestCustomOperation
    * TestTNModels
"""

import pytest

import torch
import torch.nn as nn
import tensorkrowch as tk

from typing import Sequence


AUTO_BOOL_CASES = [True, False]
# Centralize the stack/unbind runtime combinations reused across the suite.
STACK_AUTO_CASES = [
    (True, False),
    (False, False),
    (True, True),
    (False, True),
]


class TestResultantFromAxes:  # MARK: TestResultantFromAxes
    
    @pytest.fixture
    def setup(self):
        net = tk.TensorNetwork()
        node1 = tk.randn(shape=(2, 3, 4),
                         axes_names=('batch', 'left', 'right'),
                         name='node1',
                         network=net)
        node2 = tk.randn(shape=(4, 5),
                         axes_names=('left', 'right'),
                         name='node2',
                         network=net)
        node1['right'] ^ node2['left']
        return net, node1, node2
    
    def test_inherited_and_new_axes(self, setup):
        net, node1, node2 = setup
        edges = net.edges[:]
        
        new_node = tk.operations._create_resultant_from_axes(
            axes=[node1['batch'].axis1, node1['right'].axis1, 'new'],
            name='custom',
            network=net,
            tensor=torch.randn(2, 4, 6))
        assert new_node.is_resultant()
        assert new_node.axes_names == ['batch', 'right', 'new']
        assert new_node['batch'] is node1['batch']
        assert new_node['right'] is node1['right']
        assert new_node.neighbours('right') is node2
        assert new_node['new'].is_dangling()
        assert new_node['new'].is_attached_to(new_node)
        
        net.reset()
        assert net.resultant_nodes == dict()
        assert net.edges == edges
        assert node1.neighbours('right') is node2
    
    def test_no_axes(self, setup):
        net, _, _ = setup
        new_node = tk.operations._create_resultant_from_axes(
            axes=[], name='custom', network=net, tensor=torch.tensor(2.))
        assert new_node.shape == ()
    
    def test_stack_axes(self, setup):
        net, _, _ = setup
        nodes = [tk.randn(shape=(3, 4),
                          axes_names=('left', 'right'),
                          network=net)
                 for _ in range(5)]
        stack_node = tk.stack(nodes)
        
        new_node = tk.operations._create_resultant_from_axes(
            axes=[stack_node['stack'].axis1, stack_node['left'].axis1],
            name='custom',
            network=net,
            tensor=torch.randn(5, 3))
        assert isinstance(new_node, tk.StackNode)
        assert new_node.axes_names == ['stack', 'left']
        
        # The rest of axes should come from (Param)StackNodes
        with pytest.raises(ValueError):
            tk.operations._create_resultant_from_axes(
                axes=[stack_node['stack'].axis1, 'new'],
                name='custom',
                network=net,
                tensor=torch.randn(5, 3))
    
    def test_errors(self, setup):
        net, node1, _ = setup
        
        # Wrong number of dimensions
        with pytest.raises(ValueError):
            tk.operations._create_resultant_from_axes(
                axes=[node1['batch'].axis1],
                name='custom',
                network=net,
                tensor=torch.randn(2, 3))
        
        # Size of inherited edge changed
        with pytest.raises(ValueError):
            tk.operations._create_resultant_from_axes(
                axes=[node1['left'].axis1],
                name='custom',
                network=net,
                tensor=torch.randn(7))
        
        # Wrong type of axis
        with pytest.raises(TypeError):
            tk.operations._create_resultant_from_axes(
                axes=[0],
                name='custom',
                network=net,
                tensor=torch.randn(2))


class TestPermute:  # MARK: TestPermute

    def test_permute_top_level(self):
        tensor = torch.arange(20, dtype=torch.float32).reshape(2, 5, 2)
        node = tk.Node(axes_names=('left', 'input', 'right'),
                       name='node',
                       tensor=tensor)

        permuted_node = tk.permute(node, (0, 2, 1))

        assert permuted_node.shape == (2, 2, 5)
        assert torch.equal(permuted_node.tensor, tensor.permute(0, 2, 1))

    def test_permute_top_level_in_place(self):
        tensor = torch.arange(20, dtype=torch.float32).reshape(2, 5, 2)
        node = tk.Node(axes_names=('left', 'input', 'right'),
                       name='node',
                       tensor=tensor)

        permuted_node = tk.permute_(node, (0, 2, 1))

        assert permuted_node.shape == (2, 2, 5)
        assert torch.equal(permuted_node.tensor, tensor.permute(0, 2, 1))
        assert node.network is None

    def test_permute_node(self):
        node = tk.Node(shape=(2, 5, 2),
                       axes_names=('left', 'input', 'right'),
                       name='node',
                       init_method='randn')
        permuted_node = node.permute((0, 2, 1))

        assert permuted_node['left']._nodes[permuted_node.is_node1('left')] == \
               node['left']._nodes[node.is_node1('left')]
        assert permuted_node['input']._nodes[permuted_node.is_node1('left')] == \
               node['input']._nodes[node.is_node1('left')]
        assert permuted_node['right']._nodes[permuted_node.is_node1('left')] == \
               node['right']._nodes[node.is_node1('left')]

        assert permuted_node[0]._nodes[permuted_node.is_node1('left')] == \
               node[0]._nodes[node.is_node1('left')]
        assert permuted_node[1]._nodes[permuted_node.is_node1('left')] == \
               node[2]._nodes[node.is_node1('left')]
        assert permuted_node[2]._nodes[permuted_node.is_node1('left')] == \
               node[1]._nodes[node.is_node1('left')]

        assert torch.equal(permuted_node.tensor, node.tensor.permute(0, 2, 1))
        
        # Repeat
        permuted_node = node.permute((0, 2, 1))
    
    def test_permute_node_from_list(self):
        node = tk.Node(shape=(2, 5, 2),
                       axes_names=('left', 'input', 'right'),
                       name='node',
                       init_method='randn')
        permuted_node = node.permute([0, 2, 1])

        assert permuted_node['left']._nodes[permuted_node.is_node1('left')] == \
               node['left']._nodes[node.is_node1('left')]
        assert permuted_node['input']._nodes[permuted_node.is_node1('left')] == \
               node['input']._nodes[node.is_node1('left')]
        assert permuted_node['right']._nodes[permuted_node.is_node1('left')] == \
               node['right']._nodes[node.is_node1('left')]

        assert permuted_node[0]._nodes[permuted_node.is_node1('left')] == \
               node[0]._nodes[node.is_node1('left')]
        assert permuted_node[1]._nodes[permuted_node.is_node1('left')] == \
               node[2]._nodes[node.is_node1('left')]
        assert permuted_node[2]._nodes[permuted_node.is_node1('left')] == \
               node[1]._nodes[node.is_node1('left')]

        assert torch.equal(permuted_node.tensor, node.tensor.permute(0, 2, 1))
        
        # Repeat
        permuted_node = node.permute([0, 2, 1])

    def test_permute_node_in_place(self):
        node = tk.Node(shape=(2, 5, 2),
                       axes_names=('left', 'input', 'right'),
                       name='node',
                       init_method='randn')
        # Now ``permuted_node`` is replacing ``node`` in the network
        permuted_node = node.permute_((0, 2, 1))

        assert permuted_node['left']._nodes[permuted_node.is_node1('left')] == \
               node['left']._nodes[node.is_node1('left')]
        assert permuted_node['input']._nodes[permuted_node.is_node1('left')] == \
               node['input']._nodes[node.is_node1('left')]
        assert permuted_node['right']._nodes[permuted_node.is_node1('left')] == \
               node['right']._nodes[node.is_node1('left')]

        assert permuted_node[0]._nodes[permuted_node.is_node1('left')] == \
               node[0]._nodes[node.is_node1('left')]
        assert permuted_node[1]._nodes[permuted_node.is_node1('left')] == \
               node[2]._nodes[node.is_node1('left')]
        assert permuted_node[2]._nodes[permuted_node.is_node1('left')] == \
               node[1]._nodes[node.is_node1('left')]

        assert torch.equal(permuted_node.tensor, node.tensor.permute(0, 2, 1))

    def test_permute_paramnode(self):
        node = tk.ParamNode(shape=(2, 5, 2),
                            axes_names=('left', 'input', 'right'),
                            name='node',
                            init_method='randn')
        permuted_node = node.permute((0, 2, 1))

        assert permuted_node['left']._nodes[permuted_node.is_node1('left')] == \
               node['left']._nodes[node.is_node1('left')]
        assert permuted_node['input']._nodes[permuted_node.is_node1('left')] == \
               node['input']._nodes[node.is_node1('left')]
        assert permuted_node['right']._nodes[permuted_node.is_node1('left')] == \
               node['right']._nodes[node.is_node1('left')]

        assert permuted_node[0]._nodes[permuted_node.is_node1('left')] == \
               node[0]._nodes[node.is_node1('left')]
        assert permuted_node[1]._nodes[permuted_node.is_node1('left')] == \
               node[2]._nodes[node.is_node1('left')]
        assert permuted_node[2]._nodes[permuted_node.is_node1('left')] == \
               node[1]._nodes[node.is_node1('left')]

        assert torch.equal(permuted_node.tensor, node.tensor.permute(0, 2, 1))

        # Compute gradients
        permuted_node.sum().backward()
        assert not torch.equal(node.grad, torch.zeros(node.shape))
        node.network.zero_grad(set_to_none=False)
        assert torch.equal(node.grad, torch.zeros(node.shape))

    def test_permute_paramnode_in_place(self):
        node = tk.ParamNode(shape=(2, 5, 2),
                            axes_names=('left', 'input', 'right'),
                            name='node',
                            init_method='randn')
        # Now ``permuted_node`` is replacing ``node`` in the network
        permuted_node = node.permute_((0, 2, 1))

        assert permuted_node['left']._nodes[permuted_node.is_node1('left')] == \
               node['left']._nodes[node.is_node1('left')]
        assert permuted_node['input']._nodes[permuted_node.is_node1('left')] == \
               node['input']._nodes[node.is_node1('left')]
        assert permuted_node['right']._nodes[permuted_node.is_node1('left')] == \
               node['right']._nodes[node.is_node1('left')]

        assert permuted_node[0]._nodes[permuted_node.is_node1('left')] == \
               node[0]._nodes[node.is_node1('left')]
        assert permuted_node[1]._nodes[permuted_node.is_node1('left')] == \
               node[2]._nodes[node.is_node1('left')]
        assert permuted_node[2]._nodes[permuted_node.is_node1('left')] == \
               node[1]._nodes[node.is_node1('left')]

        assert torch.equal(permuted_node.tensor, node.tensor.permute(0, 2, 1))


class TestTensorOps:  # MARK: TestTensorOps

    @pytest.fixture
    def setup(self):
        node1 = tk.Node(shape=(2, 3),
                        axes_names=('left', 'right'),
                        name='node1',
                        init_method='randn')
        node2 = tk.Node(shape=(4, 5),
                        axes_names=('left', 'right'),
                        name='node2',
                        init_method='randn')
        return node1, node2

    def test_top_level_tensor_ops(self):
        net = tk.TensorNetwork()
        tensor1 = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        tensor2 = torch.arange(6, 12, dtype=torch.float32).reshape(2, 3)
        node1 = tk.Node(axes_names=('left', 'right'),
                        name='node1',
                        network=net,
                        tensor=tensor1)
        node2 = tk.Node(axes_names=('left', 'right'),
                        name='node2',
                        network=net,
                        tensor=tensor2)

        assert torch.equal(tk.mul(node1, node2).tensor, tensor1 * tensor2)
        assert torch.equal(tk.div(node1, node2).tensor, tensor1 / tensor2)
        assert torch.equal(tk.add(node1, node2).tensor, tensor1 + tensor2)
        assert torch.equal(tk.sub(node1, node2).tensor, tensor1 - tensor2)

    def test_top_level_tprod(self):
        net = tk.TensorNetwork()
        tensor1 = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        tensor2 = torch.arange(20, dtype=torch.float32).reshape(4, 5)
        node1 = tk.Node(axes_names=('left', 'right'),
                        name='node1',
                        network=net,
                        tensor=tensor1)
        node2 = tk.Node(axes_names=('up', 'down'),
                        name='node2',
                        network=net,
                        tensor=tensor2)

        result = tk.tprod(node1, node2)

        assert result.shape == (2, 3, 4, 5)
        assert torch.equal(result.tensor,
                           torch.outer(tensor1.flatten(),
                                       tensor2.flatten()).reshape(2, 3, 4, 5))

    def test_node_method_tensor_ops(self):
        net = tk.TensorNetwork()
        tensor1 = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        tensor2 = torch.arange(6, 12, dtype=torch.float32).reshape(2, 3)
        node1 = tk.Node(axes_names=('left', 'right'),
                        name='node1',
                        network=net,
                        tensor=tensor1)
        node2 = tk.Node(axes_names=('left', 'right'),
                        name='node2',
                        network=net,
                        tensor=tensor2)

        assert torch.equal(node1.mul(node2).tensor, tensor1 * tensor2)
        assert torch.equal(node1.div(node2).tensor, tensor1 / tensor2)
        assert torch.equal(node1.add(node2).tensor, tensor1 + tensor2)
        assert torch.equal(node1.sub(node2).tensor, tensor1 - tensor2)

    def test_node_method_tprod(self):
        net = tk.TensorNetwork()
        tensor1 = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        tensor2 = torch.arange(20, dtype=torch.float32).reshape(4, 5)
        node1 = tk.Node(axes_names=('left', 'right'),
                        name='node1',
                        network=net,
                        tensor=tensor1)
        node2 = tk.Node(axes_names=('up', 'down'),
                        name='node2',
                        network=net,
                        tensor=tensor2)

        result = node1.tprod(node2)

        assert result.shape == (2, 3, 4, 5)
        assert torch.equal(result.tensor,
                           torch.outer(tensor1.flatten(),
                                       tensor2.flatten()).reshape(2, 3, 4, 5))

    def test_tprod(self, setup):
        node1, node2 = setup

        # Tensor product cannot be performed between nodes in different networks
        with pytest.raises(ValueError):
            node3 = node1 % node2

        net = tk.TensorNetwork()
        node1.network = net
        node2.network = net

        assert node1.successors == dict()
        assert node2.successors == dict()

        node3 = node1 % node2
        assert node3.shape == (2, 3, 4, 5)
        assert node3.edges == node1.edges + node2.edges
        assert node1.successors != dict()
        assert node1.successors['tprod'][(node1, node2)].child == node3
        assert node2.successors == dict()

        result_tensor = node3.tensor

        # Second time
        node3 = node1 % node2
        assert torch.equal(result_tensor, node3.tensor)

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 1

        net.reset()
        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        node1[1].change_size(node2[0].size())
        node1[1] ^ node2[0]
        # Tensor product cannot be performed between connected nodes
        with pytest.raises(ValueError):
            node3 = node1 % node2

    def test_mul(self, setup):
        node1, node2 = setup
        node1[0].change_size(2)
        node1[1].change_size(2)
        node2[0].change_size(2)
        node2[1].change_size(2)

        # Tensor product cannot be performed between nodes in different networks
        with pytest.raises(ValueError):
            node3 = node1 * node2

        net = tk.TensorNetwork()
        node1.network = net
        node2.network = net

        assert node1.successors == dict()
        assert node2.successors == dict()

        node3 = node1 * node2
        assert node3.shape == (2, 2)
        assert node3.edges == node1.edges
        assert node1.successors != dict()
        assert node1.successors['mul'][(node1, node2)].child == node3
        assert node2.successors == dict()

        result_tensor = node3.tensor

        # Second time
        node3 = node1 * node2
        assert torch.equal(result_tensor, node3.tensor)

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 1

        net.reset()
        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        node1[1] ^ node2[0]
        # Tensor product cannot be performed between connected nodes
        with pytest.raises(ValueError):
            node3 = node1 % node2
    
    def test_mul_with_tensor(self, setup):
        node1, _ = setup
        
        assert node1.successors == dict()
        
        node2 = node1 * torch.randn(node1.shape)
        assert node2.shape == (2, 3)
        assert node2.edges == node1.edges
        assert node1.successors != dict()
        assert node1.successors['mul'][(node1,)].child == node2

        # Second time (with maybe different tensor)
        node3 = node1 * torch.randn(node1.shape)
        assert node2 is node3
        
        # Third time (with maybe another type of operand)
        node4 = node1 * 5.
        assert node2 is node4
        
        # Operating in the opposite order raises an error
        with pytest.raises(TypeError):
            _ = 3. * node1
    
    def test_div(self, setup):
        node1, node2 = setup
        node1[0].change_size(2)
        node1[1].change_size(2)
        node2[0].change_size(2)
        node2[1].change_size(2)

        # Tensor product cannot be performed between nodes in different networks
        with pytest.raises(ValueError):
            node3 = node1 / node2

        net = tk.TensorNetwork()
        node1.network = net
        node2.network = net

        assert node1.successors == dict()
        assert node2.successors == dict()

        node3 = node1 / node2
        assert node3.shape == (2, 2)
        assert node3.edges == node1.edges
        assert node1.successors != dict()
        assert node1.successors['div'][(node1, node2)].child == node3
        assert node2.successors == dict()

        result_tensor = node3.tensor

        # Second time
        node3 = node1 / node2
        assert torch.equal(result_tensor, node3.tensor)

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 1

        net.reset()
        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        node1[1] ^ node2[0]
        # Tensor product cannot be performed between connected nodes
        with pytest.raises(ValueError):
            node3 = node1 % node2
    
    def test_div_with_tensor(self, setup):
        node1, _ = setup
        
        assert node1.successors == dict()
        
        node2 = node1 / torch.randn(node1.shape)
        assert node2.shape == (2, 3)
        assert node2.edges == node1.edges
        assert node1.successors != dict()
        assert node1.successors['div'][(node1,)].child == node2

        # Second time (with maybe different tensor)
        node3 = node1 / torch.randn(node1.shape)
        assert node2 is node3
        
        # Third time (with maybe another type of operand)
        node4 = node1 / 5.
        assert node2 is node4
        
        # Operating in the opposite order raises an error
        with pytest.raises(TypeError):
            _ = 3. * node1

    def test_add(self, setup):
        node1, node2 = setup
        node1[0].change_size(2)
        node1[1].change_size(2)
        node2[0].change_size(2)
        node2[1].change_size(2)

        # Tensor product cannot be performed between nodes in different networks
        with pytest.raises(ValueError):
            node3 = node1 + node2

        net = tk.TensorNetwork()
        node1.network = net
        node2.network = net

        assert node1.successors == dict()
        assert node2.successors == dict()

        node3 = node1 + node2
        assert node3.shape == (2, 2)
        assert node3.edges == node1.edges
        assert node1.successors != dict()
        assert node1.successors['add'][(node1, node2)].child == node3
        assert node2.successors == dict()

        result_tensor = node3.tensor

        # Second time
        node3 = node1 + node2
        assert torch.equal(result_tensor, node3.tensor)

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 1

        net.reset()
        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        node1[1] ^ node2[0]
        # Tensor product cannot be performed between connected nodes
        with pytest.raises(ValueError):
            node3 = node1 % node2
    
    def test_add_with_tensor(self, setup):
        node1, _ = setup
        
        assert node1.successors == dict()
        
        node2 = node1 + torch.randn(node1.shape)
        assert node2.shape == (2, 3)
        assert node2.edges == node1.edges
        assert node1.successors != dict()
        assert node1.successors['add'][(node1,)].child == node2

        # Second time (with maybe different tensor)
        node3 = node1 + torch.randn(node1.shape)
        assert node2 is node3
        
        # Third time (with maybe another type of operand)
        node4 = node1 + 5.
        assert node2 is node4
        
        # Operating in the opposite order raises an error
        with pytest.raises(TypeError):
            _ = 3. * node1

    def test_sub(self, setup):
        node1, node2 = setup
        node1[0].change_size(2)
        node1[1].change_size(2)
        node2[0].change_size(2)
        node2[1].change_size(2)

        # Tensor product cannot be performed between nodes in different networks
        with pytest.raises(ValueError):
            node3 = node1 - node2

        net = tk.TensorNetwork()
        node1.network = net
        node2.network = net

        assert node1.successors == dict()
        assert node2.successors == dict()

        node3 = node1 - node2
        assert node3.shape == (2, 2)
        assert node3.edges == node1.edges
        assert node1.successors != dict()
        assert node1.successors['sub'][(node1, node2)].child == node3
        assert node2.successors == dict()

        result_tensor = node3.tensor

        # Second time
        node3 = node1 - node2
        assert torch.equal(result_tensor, node3.tensor)

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 1

        net.reset()
        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        node1[1] ^ node2[0]
        # Tensor product cannot be performed between connected nodes
        with pytest.raises(ValueError):
            node3 = node1 % node2
    
    def test_sub_with_tensor(self, setup):
        node1, _ = setup
        
        assert node1.successors == dict()
        
        node2 = node1 - torch.randn(node1.shape)
        assert node2.shape == (2, 3)
        assert node2.edges == node1.edges
        assert node1.successors != dict()
        assert node1.successors['sub'][(node1,)].child == node2

        # Second time (with maybe different tensor)
        node3 = node1 - torch.randn(node1.shape)
        assert node2 is node3
        
        # Third time (with maybe another type of operand)
        node4 = node1 - 5.
        assert node2 is node4
        
        # Operating in the opposite order raises an error
        with pytest.raises(TypeError):
            _ = 3. * node1
    
    def test_tensor_ops_stack(self):
        net = tk.TensorNetwork()
        nodes = [tk.randn(shape=(2, 3),
                          axes_names=('left', 'right'),
                          network=net,
                          dtype=torch.complex64)
                 for _ in range(4)]
        others = [tk.randn(shape=(2, 3),
                           axes_names=('left', 'right'),
                           network=net,
                           dtype=torch.complex64)
                  for _ in range(4)]
        stack = tk.stack(nodes)
        other_stack = tk.stack(others)
        tensor = torch.randn(4, 2, 3, dtype=torch.complex64)
        
        # Results keep the "stack" axis, so they are StackNodes. Each one is
        # checked before the next operation, since ``stack * 2.`` and
        # ``stack * tensor`` share their resultant node
        cases = [
            (lambda: stack * 2., lambda t, o, i: t * 2.),
            (lambda: stack * tensor, lambda t, o, i: t * tensor[i]),
            (lambda: stack * other_stack, lambda t, o, i: t * o),
            (lambda: stack / other_stack, lambda t, o, i: t / o),
            (lambda: stack + other_stack, lambda t, o, i: t + o),
            (lambda: stack - 1., lambda t, o, i: t - 1.),
            (lambda: stack.conj(), lambda t, o, i: t.conj()),
            (lambda: stack.renormalize(axis='right'),
             lambda t, o, i: t / t.norm(dim=1, keepdim=True)),
            (lambda: stack.permute(('stack', 'right', 'left')),
             lambda t, o, i: t.permute(1, 0)),
        ]
        for operation, expected in cases:
            result = operation()
            assert isinstance(result, tk.StackNode)
            for i, (unbound, node, other) in enumerate(
                    zip(tk.unbind(result), nodes, others)):
                assert torch.allclose(unbound.tensor,
                                      expected(node.tensor, other.tensor, i))
        
        # The "stack" axis can only be the first one
        with pytest.raises(ValueError):
            stack.permute(('left', 'stack', 'right'))
    
    @pytest.mark.parametrize('then_mul', [True, False])
    def test_tprod_in_forward(self, then_mul):
        
        class Net(tk.TensorNetwork):
            
            def __init__(self):
                super().__init__()
                self.node1 = tk.randn(shape=(2,),
                                      axes_names=('left',),
                                      network=self,
                                      param_node=True)
                self.node2 = tk.randn(shape=(3,),
                                      axes_names=('right',),
                                      network=self,
                                      param_node=True)
            
            def contract(self):
                result = self.node1 % self.node2
                if then_mul:
                    # Reads the result of tprod, which can be erased
                    result = result * 2.
                return result
        
        net = Net()
        expected = torch.outer(net.node1.tensor, net.node2.tensor)
        if then_mul:
            expected = expected * 2.
        
        for _ in range(2):
            assert torch.allclose(net(), expected)
        net.trace()
        for _ in range(2):
            assert torch.allclose(net(), expected)
    
    @pytest.mark.parametrize('operand', ['tensor', 'number'])
    def test_tensor_ops_with_tensor_in_forward(self, operand):

        class Net(tk.TensorNetwork):

            def __init__(self, other):
                super().__init__()
                self.node = tk.randn(shape=(2, 3),
                                     axes_names=('left', 'right'),
                                     network=self,
                                     param_node=True)
                self.other = other

            def contract(self):
                result = self.node * self.other
                result = result / self.other
                result = result + self.other
                return result - self.other

        if operand == 'tensor':
            other = torch.rand(2, 3) + 1.
        else:
            other = 2.
        net = Net(other)

        expected = (net.node.tensor * other / other + other) - other
        for _ in range(2):
            assert torch.allclose(net(), expected)

        # Operations are replayed with the same tensor or number
        net.trace()
        for _ in range(2):
            assert torch.allclose(net(), expected)

    def test_renormalize(self):
        node1 = tk.randn(shape=(3, 3, 3),
                         axes_names=('left', 'input', 'right'))
        assert node1.successors == dict()
        
        node2 = tk.renormalize(node1)
        assert node2 is not node1
        assert node2.shape == (3, 3, 3)
        assert node2.tensor.norm().isclose(torch.tensor(1.))
        assert node1.successors != dict()
        
        # Repeat
        node2 = tk.renormalize(node1)
        
        node3 = node1.renormalize(p=1, axis='left')
        assert node3 is not node1
        assert node3 is not node2
        assert node3.shape == (3, 3, 3)
        assert node3.tensor.norm(p=1, dim=0).allclose(torch.ones(3, 3))
        assert node1.successors != dict()
        
        # Repeat
        node3 = node1.renormalize(p=1, axis='left')
        
        node4 = node1.renormalize(axis=['left', 'right'])
        assert node4 is not node1
        assert node4 is not node2
        assert node4 is not node3
        assert node4.shape == (3, 3, 3)
        assert node4.tensor.norm(dim=[0, 2]).allclose(torch.ones(3))
        assert node1.successors != dict()
        
        # Repeat
        node4 = node1.renormalize(axis=['left', 'right'])
    
    def test_conj(self):
        node1 = tk.randn(shape=(3, 3, 3),
                         axes_names=('left', 'input', 'right'),
                         dtype=torch.complex64)
        assert node1.successors == dict()
        
        node2 = tk.conj(node1)
        assert node2 is not node1
        assert node2.shape == (3, 3, 3)
        assert (node2.tensor == node1.tensor.conj()).all()
        assert node2.is_conj()
        assert node1.successors != dict()
        
        # Repeat
        node2 = tk.conj(node1)

    @pytest.fixture
    def setup_param(self):
        node1 = tk.ParamNode(shape=(2, 3),
                             axes_names=('left', 'right'),
                             name='node1',
                             init_method='randn')
        node2 = tk.ParamNode(shape=(4, 5),
                             axes_names=('left', 'right'),
                             name='node2',
                             init_method='randn')
        return node1, node2

    def test_tprod_param(self, setup_param):
        node1, node2 = setup_param

        # Tensor product cannot be performed between nodes in different networks
        with pytest.raises(ValueError):
            node3 = node1 % node2

        net = tk.TensorNetwork()
        node1.network = net
        node2.network = net

        assert node1.successors == dict()
        assert node2.successors == dict()

        node3 = node1 % node2
        assert node3.shape == (2, 3, 4, 5)
        assert node3.edges == node1.edges + node2.edges
        assert node1.successors != dict()
        assert node1.successors['tprod'][(node1, node2)].child == node3
        assert node2.successors == dict()

        result_tensor = node3.tensor

        # Second time
        node3 = node1 % node2
        assert torch.equal(result_tensor, node3.tensor)

        # Compute gradients
        node3.sum().backward()
        assert not torch.equal(node1.grad, torch.zeros(node1.shape))
        assert not torch.equal(node2.grad, torch.zeros(node2.shape))
        net.zero_grad(set_to_none=False)
        assert torch.equal(node1.grad, torch.zeros(node1.shape))
        assert torch.equal(node2.grad, torch.zeros(node2.shape))

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 1

        net.reset()
        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        node1[1].change_size(node2[0].size())
        node1[1] ^ node2[0]
        # Tensor product cannot be performed between connected nodes
        with pytest.raises(ValueError):
            node3 = node1 % node2

    def test_mul_param(self, setup_param):
        node1, node2 = setup_param
        node1[0].change_size(2)
        node1[1].change_size(2)
        node2[0].change_size(2)
        node2[1].change_size(2)

        # Tensor product cannot be performed between nodes in different networks
        with pytest.raises(ValueError):
            node3 = node1 * node2

        net = tk.TensorNetwork()
        node1.network = net
        node2.network = net

        assert node1.successors == dict()
        assert node2.successors == dict()

        node3 = node1 * node2
        assert node3.shape == (2, 2)
        assert node3.edges == node1.edges
        assert node1.successors != dict()
        assert node1.successors['mul'][(node1, node2)].child == node3
        assert node2.successors == dict()

        result_tensor = node3.tensor

        # Second time
        node3 = node1 * node2
        assert torch.equal(result_tensor, node3.tensor)

        # Compute gradients
        node3.sum().backward()
        assert not torch.equal(node1.grad, torch.zeros(node1.shape))
        assert not torch.equal(node2.grad, torch.zeros(node2.shape))
        net.zero_grad(set_to_none=False)
        assert torch.equal(node1.grad, torch.zeros(node1.shape))
        assert torch.equal(node2.grad, torch.zeros(node2.shape))

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 1

        net.reset()
        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        node1[1] ^ node2[0]
        # Tensor product cannot be performed between connected nodes
        with pytest.raises(ValueError):
            node3 = node1 % node2
    
    def test_mul_with_tensor_param(self, setup_param):
        node1, _ = setup_param
        
        assert node1.successors == dict()
        
        node2 = node1 * torch.randn(node1.shape)
        assert node2.shape == (2, 3)
        assert node2.edges == node1.edges
        assert node1.successors != dict()
        assert node1.successors['mul'][(node1,)].child == node2

        # Second time (with maybe different tensor)
        node3 = node1 * torch.randn(node1.shape)
        assert node2 is node3
        
        # Third time (with maybe another type of operand)
        node4 = node1 * 5.
        assert node2 is node4
        
        # Operating in the opposite order raises an error
        with pytest.raises(TypeError):
            _ = 3. * node1
    
    def test_div_param(self, setup_param):
        node1, node2 = setup_param
        node1[0].change_size(2)
        node1[1].change_size(2)
        node2[0].change_size(2)
        node2[1].change_size(2)

        # Tensor product cannot be performed between nodes in different networks
        with pytest.raises(ValueError):
            node3 = node1 / node2

        net = tk.TensorNetwork()
        node1.network = net
        node2.network = net

        assert node1.successors == dict()
        assert node2.successors == dict()

        node3 = node1 / node2
        assert node3.shape == (2, 2)
        assert node3.edges == node1.edges
        assert node1.successors != dict()
        assert node1.successors['div'][(node1, node2)].child == node3
        assert node2.successors == dict()

        result_tensor = node3.tensor

        # Second time
        node3 = node1 / node2
        assert torch.equal(result_tensor, node3.tensor)

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 1

        net.reset()
        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        node1[1] ^ node2[0]
        # Tensor product cannot be performed between connected nodes
        with pytest.raises(ValueError):
            node3 = node1 % node2
    
    def test_div_with_tensor_param(self, setup_param):
        node1, _ = setup_param
        
        assert node1.successors == dict()
        
        node2 = node1 / torch.randn(node1.shape)
        assert node2.shape == (2, 3)
        assert node2.edges == node1.edges
        assert node1.successors != dict()
        assert node1.successors['div'][(node1,)].child == node2

        # Second time (with maybe different tensor)
        node3 = node1 / torch.randn(node1.shape)
        assert node2 is node3
        
        # Third time (with maybe another type of operand)
        node4 = node1 / 5.
        assert node2 is node4
        
        # Operating in the opposite order raises an error
        with pytest.raises(TypeError):
            _ = 3. * node1

    def test_add_param(self, setup_param):
        node1, node2 = setup_param
        node1[0].change_size(2)
        node1[1].change_size(2)
        node2[0].change_size(2)
        node2[1].change_size(2)

        # Tensor product cannot be performed between nodes in different networks
        with pytest.raises(ValueError):
            node3 = node1 + node2

        net = tk.TensorNetwork()
        node1.network = net
        node2.network = net

        assert node1.successors == dict()
        assert node2.successors == dict()

        node3 = node1 + node2
        assert node3.shape == (2, 2)
        assert node3.edges == node1.edges
        assert node1.successors != dict()
        assert node1.successors['add'][(node1, node2)].child == node3
        assert node2.successors == dict()

        result_tensor = node3.tensor

        # Second time
        node3 = node1 + node2
        assert torch.equal(result_tensor, node3.tensor)

        # Compute gradients
        node3.sum().backward()
        assert not torch.equal(node1.grad, torch.zeros(node1.shape))
        assert not torch.equal(node2.grad, torch.zeros(node2.shape))
        net.zero_grad(set_to_none=False)
        assert torch.equal(node1.grad, torch.zeros(node1.shape))
        assert torch.equal(node2.grad, torch.zeros(node2.shape))

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 1

        net.reset()
        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        node1[1] ^ node2[0]
        # Tensor product cannot be performed between connected nodes
        with pytest.raises(ValueError):
            node3 = node1 % node2
    
    def test_add_with_tensor_param(self, setup_param):
        node1, _ = setup_param
        
        assert node1.successors == dict()
        
        node2 = node1 + torch.randn(node1.shape)
        assert node2.shape == (2, 3)
        assert node2.edges == node1.edges
        assert node1.successors != dict()
        assert node1.successors['add'][(node1,)].child == node2

        # Second time (with maybe different tensor)
        node3 = node1 + torch.randn(node1.shape)
        assert node2 is node3
        
        # Third time (with maybe another type of operand)
        node4 = node1 + 5.
        assert node2 is node4
        
        # Operating in the opposite order raises an error
        with pytest.raises(TypeError):
            _ = 3. * node1

    def test_sub_param(self, setup_param):
        node1, node2 = setup_param
        node1[0].change_size(2)
        node1[1].change_size(2)
        node2[0].change_size(2)
        node2[1].change_size(2)

        # Tensor product cannot be performed between nodes in different networks
        with pytest.raises(ValueError):
            node3 = node1 - node2

        net = tk.TensorNetwork()
        node1.network = net
        node2.network = net

        assert node1.successors == dict()
        assert node2.successors == dict()

        node3 = node1 - node2
        assert node3.shape == (2, 2)
        assert node3.edges == node1.edges
        assert node1.successors != dict()
        assert node1.successors['sub'][(node1, node2)].child == node3
        assert node2.successors == dict()

        result_tensor = node3.tensor

        # Second time
        node3 = node1 - node2
        assert torch.equal(result_tensor, node3.tensor)

        # Compute gradients
        node3.sum().backward()
        assert not torch.equal(node1.grad, torch.zeros(node1.shape))
        assert not torch.equal(node2.grad, torch.zeros(node2.shape))
        net.zero_grad(set_to_none=False)
        assert torch.equal(node1.grad, torch.zeros(node1.shape))
        assert torch.equal(node2.grad, torch.zeros(node2.shape))

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 1

        net.reset()
        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        node1[1] ^ node2[0]
        # Tensor product cannot be performed between connected nodes
        with pytest.raises(ValueError):
            node3 = node1 % node2
    
    def test_sub_with_tensor_param(self, setup_param):
        node1, _ = setup_param
        
        assert node1.successors == dict()
        
        node2 = node1 - torch.randn(node1.shape)
        assert node2.shape == (2, 3)
        assert node2.edges == node1.edges
        assert node1.successors != dict()
        assert node1.successors['sub'][(node1,)].child == node2

        # Second time (with maybe different tensor)
        node3 = node1 - torch.randn(node1.shape)
        assert node2 is node3
        
        # Third time (with maybe another type of operand)
        node4 = node1 - 5.
        assert node2 is node4
        
        # Operating in the opposite order raises an error
        with pytest.raises(TypeError):
            _ = 3. * node1
    
    def test_renormalize_param(self):
        node1 = tk.randn(shape=(3, 3, 3),
                         axes_names=('left', 'input', 'right'),
                         param_node=True)
        assert node1.successors == dict()
        
        node2 = tk.renormalize(node1)
        assert node2 is not node1
        assert node2.shape == (3, 3, 3)
        assert node2.tensor.norm().isclose(torch.tensor(1.))
        assert node1.successors != dict()
        
        # Repeat
        node2 = tk.renormalize(node1)
        
        node3 = node1.renormalize(p=1, axis='left')
        assert node3 is not node1
        assert node3 is not node2
        assert node3.shape == (3, 3, 3)
        assert node3.tensor.norm(p=1, dim=0).allclose(torch.ones(3, 3))
        assert node1.successors != dict()
        
        # Repeat
        node3 = node1.renormalize(p=1, axis='left')
        
        node4 = node1.renormalize(axis=['left', 'right'])
        assert node4 is not node1
        assert node4 is not node2
        assert node4 is not node3
        assert node4.shape == (3, 3, 3)
        assert node4.tensor.norm(dim=[0, 2]).allclose(torch.ones(3))
        assert node1.successors != dict()
        
        # Repeat
        node4 = node1.renormalize(axis=['left', 'right'])
    
    def test_conj_param(self):
        node1 = tk.randn(shape=(3, 3, 3),
                         axes_names=('left', 'input', 'right'),
                         param_node=True,
                         dtype=torch.complex64)
        assert node1.successors == dict()
        
        node2 = tk.conj(node1)
        assert node2 is not node1
        assert node2.shape == (3, 3, 3)
        assert (node2.tensor == node1.tensor.conj()).all()
        assert node2.is_conj()
        assert node1.successors != dict()
        
        # Repeat
        node2 = tk.conj(node1)
    
    def test_conj_real_param_grad(self):
        # conj of a real tensor returns the parameter itself, which a
        # resultant node used to detach in the first call
        node = tk.randn(shape=(2, 3), param_node=True, dtype=torch.float64)
        for _ in range(2):
            result = tk.conj(node)
            grad, = torch.autograd.grad((result.tensor ** 2).sum(),
                                        [node.tensor])
            assert torch.allclose(grad, 2 * node.tensor)


def _split_rank_high_rank_tensor():
    return torch.eye(10, 15).expand(10, 10, 15).reshape(10, 2, 5, 5, 3)


def _split_rank_low_rank_tensor():
    tensor = torch.zeros(10, 15)
    tensor[0, 0] = 1.
    return tensor.expand(10, 10, 15).reshape(10, 2, 5, 5, 3)


def _split_cutoff_high_rank_tensor():
    tensor = torch.zeros(10, 15)
    tensor[:10, :10] = torch.diag(
        torch.tensor([1., .9, .8, .7, .6, .5, .4, .3, .2, .1]))
    return tensor.expand(10, 10, 15).reshape(10, 2, 5, 5, 3)


def _split_cutoff_low_rank_tensor():
    tensor = torch.zeros(10, 15)
    tensor[:5, :5] = torch.diag(torch.tensor([1., .8, .6, .4, .2]))
    return tensor.expand(10, 10, 15).reshape(10, 2, 5, 5, 3)


class TestSplitSVD:  # MARK: TestSplitSVD

    def test_split_contracted_node(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(10, 2, 5, 4),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(10, 4, 5, 3),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node2',
                        init_method='randn',
                        network=net)
        edge = node1[3] ^ node2[1]
        result = node1 @ node2

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 1
        assert node1.successors['contract_edges'][(None, node1, node2)].child == result

        # Split result
        new_node1, new_node2 = result.split(node1_axes=['left', 'input_0'],
                                            node2_axes=['input_1', 'right'])

        assert new_node1.shape == (10, 2, 5, 10)
        assert new_node1['batch'].size() == 10
        assert new_node1['left'].size() == 2
        assert new_node1['input'].size() == 5
        assert new_node1['split'].size() == 10

        assert new_node2.shape == (10, 10, 5, 3)
        assert new_node2['batch'].size() == 10
        assert new_node2['split'].size() == 10
        assert new_node2['input'].size() == 5
        assert new_node2['right'].size() == 3

        assert len(net.nodes) == 5
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 3
        assert result.successors['split'][(result,
                                           tuple(['left', 'input_0']),
                                           tuple(['input_1', 'right']),
                                           'svd',
                                           'left',
                                           None,
                                           None,
                                           None,
                                           None,
                                           None)].child == [new_node1, new_node2]

        assert net.edges == [node1['left'], node1['input'],
                             node2['input'], node2['right']]

        # If a split node is deleted (or just the split edge is
        # disconnected), the neighbour node's split edge joins the
        # network's set of edges. This is something people shouldn't do
        net.delete_node(new_node1)
        assert net.edges == [node1['left'], node1['input'],
                             node2['input'], node2['right'],
                             new_node2['split']]

        net.delete_node(new_node2)
        assert net.edges == [node1['left'], node1['input'],
                             node2['input'], node2['right']]

    def test_split_contracted_node_disordered_axes(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(10, 2, 20, 5, 4),
                        axes_names=('batch1', 'left', 'batch2',
                                    'input', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(20, 4, 5, 3, 10),
                        axes_names=('batch2', 'left', 'input',
                                    'right', 'batch1'),
                        name='node2',
                        init_method='randn',
                        network=net)
        edge = node1['right'] ^ node2['left']
        result = node1 @ node2

        assert result.edges == [node1['batch1'], node1['batch2'],
                                node1['left'], node1['input'],
                                node2['input'], node2['right']]

        # Split result
        new_node1, new_node2 = result.split(node1_axes=['input_0', 'left'],
                                            node2_axes=['right', 'batch2', 'input_1'])

        assert new_node1.shape == (10, 5, 2, 10)
        assert new_node1.axes_names == ['batch1', 'input', 'left', 'split']

        assert new_node2.shape == (10, 10, 3, 20, 5)
        assert new_node2.axes_names == [
            'batch1', 'split', 'right', 'batch2', 'input']

    @pytest.mark.parametrize('node_cls', [tk.Node, tk.ParamNode],
                             ids=['node', 'paramnode'])
    @pytest.mark.parametrize(
        'kwargs, expected_rank, low_rank_tensor_fn, low_rank_expected_rank',
        [
            ({'rank': 7}, 7, None, 7),
            ({'cutoff': 0.4}, 6, _split_cutoff_low_rank_tensor, 3),
            ({'atol': 1.0}, 9, _split_rank_low_rank_tensor, 1),
            ({'rtol': 0.2}, 8, _split_rank_low_rank_tensor, 1),
            ({'cum_percentage': 0.9}, 9, _split_rank_low_rank_tensor, 1),
        ],
        ids=['rank', 'cutoff', 'atol', 'rtol', 'cum_percentage'],
    )
    def test_split_contracted_node_truncation_criterion(self,
                                                        node_cls,
                                                        kwargs,
                                                        expected_rank,
                                                        low_rank_tensor_fn,
                                                        low_rank_expected_rank):
        net = tk.TensorNetwork()
        node1 = node_cls(shape=(10, 2, 5, 4),
                         axes_names=('batch', 'left', 'input', 'right'),
                         name='node1',
                         init_method='randn',
                         network=net)
        node2 = node_cls(shape=(10, 4, 5, 3),
                         axes_names=('batch', 'left', 'input', 'right'),
                         name='node2',
                         init_method='randn',
                         network=net)
        edge = node1[3] ^ node2[1]
        result = node1 @ node2

        if 'cutoff' in kwargs:
            result._unrestricted_set_tensor(_split_cutoff_high_rank_tensor())
        elif any(key in kwargs for key in ('atol', 'rtol', 'cum_percentage')):
            result._unrestricted_set_tensor(_split_rank_high_rank_tensor())

        new_node1, new_node2 = result.split(node1_axes=['left', 'input_0'],
                                            node2_axes=['input_1', 'right'],
                                            **kwargs)

        assert new_node1.shape == (10, 2, 5, expected_rank)
        assert new_node1['batch'].size() == 10
        assert new_node1['left'].size() == 2
        assert new_node1['input'].size() == 5
        assert new_node1['split'].size() == expected_rank

        assert new_node2.shape == (10, expected_rank, 5, 3)
        assert new_node2['batch'].size() == 10
        assert new_node2['split'].size() == expected_rank
        assert new_node2['input'].size() == 5
        assert new_node2['right'].size() == 3

        if low_rank_tensor_fn is not None:
            result._unrestricted_set_tensor(low_rank_tensor_fn())

        new_node1, new_node2 = result.split(node1_axes=['left', 'input_0'],
                                            node2_axes=['input_1', 'right'],
                                            **kwargs)

        assert new_node1.shape == (10, 2, 5, low_rank_expected_rank)
        assert new_node2.shape == (10, low_rank_expected_rank, 5, 3)

    def test_split_contracted_node_rank_cum_percentage_cutoff(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(10, 2, 5, 4),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(10, 4, 5, 3),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node2',
                        init_method='randn',
                        network=net)
        edge = node1[3] ^ node2[1]
        result = node1 @ node2

        tensor = torch.zeros(10, 15)
        tensor[:10, :10] = torch.diag(
            torch.tensor([1., .9, .8, .7, .6, .5, .4, .3, .2, .1]))
        tensor = tensor.expand(
            10, 10, 15).reshape(10, 2, 5, 5, 3)
        result._unrestricted_set_tensor(tensor)

        # Split result
        # If several options are specified, the rank will be the one that
        # fulfills all of them, that is, the minimum rank
        new_node1, new_node2 = result.split(node1_axes=['left', 'input_0'],
                                        node2_axes=['input_1', 'right'],
                                        rank=5, # rank = 5
                                        cum_percentage=0.9, # rank = 6
                                        cutoff=0.4) # rank = 6

        assert new_node1.shape == (10, 2, 5, 5)
        assert new_node2.shape == (10, 5, 5, 3)

        # Repeat operation changing restrictions
        new_node1, new_node2 = result.split(node1_axes=['left', 'input_0'],
                                        node2_axes=['input_1', 'right'],
                                        rank=10, # rank = 10
                                        cum_percentage=0.9, # rank = 6
                                        cutoff=0.4) # rank = 6
        
        assert new_node1.shape == (10, 2, 5, 6)
        assert new_node2.shape == (10, 6, 5, 3)
        
        # Repeat operation changing restrictions
        new_node1, new_node2 = result.split(node1_axes=['left', 'input_0'],
                                        node2_axes=['input_1', 'right'],
                                        rank=10, # rank = 10
                                        cum_percentage=0.9, # rank = 6
                                        cutoff=0.1) # rank = 9

        assert new_node1.shape == (10, 2, 5, 6)
        assert new_node2.shape == (10, 6, 5, 3)
    
    def test_split_contracted_complex_node(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(10, 2, 5, 4),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node1',
                        init_method='randn',
                        dtype=torch.complex64,
                        network=net)
        node2 = tk.Node(shape=(10, 4, 5, 3),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node2',
                        init_method='randn',
                        dtype=torch.complex64,
                        network=net)
        edge = node1[3] ^ node2[1]
        result = node1 @ node2

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 1
        assert node1.successors['contract_edges'][(None, node1, node2)].child == result

        # Split result
        new_node1, new_node2 = result.split(node1_axes=['left', 'input_0'],
                                            node2_axes=['input_1', 'right'])

        assert new_node1.shape == (10, 2, 5, 10)
        assert new_node1['batch'].size() == 10
        assert new_node1['left'].size() == 2
        assert new_node1['input'].size() == 5
        assert new_node1['split'].size() == 10

        assert new_node2.shape == (10, 10, 5, 3)
        assert new_node2['batch'].size() == 10
        assert new_node2['split'].size() == 10
        assert new_node2['input'].size() == 5
        assert new_node2['right'].size() == 3

        assert len(net.nodes) == 5
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 3
        assert result.successors['split'][(result,
                                           tuple(['left', 'input_0']),
                                           tuple(['input_1', 'right']),
                                           'svd',
                                           'left',
                                           None,
                                           None,
                                           None,
                                           None,
                                           None)].child == [new_node1, new_node2]

        assert net.edges == [node1['left'], node1['input'],
                             node2['input'], node2['right']]

    def test_split_in_place(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(10, 2, 5, 4),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(10, 4, 5, 3),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node2',
                        init_method='randn',
                        network=net)
        node3 = tk.Node(shape=(10, 3, 5, 7),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node3',
                        init_method='randn',
                        network=net)
        edge = node1['right'] ^ node2['left']
        node2['right'] ^ node3['left']

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 3
        assert len(net.resultant_nodes) == 0

        result = node1.contract_between_(node2)

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0
        assert node1.network != net
        assert node2.network != net

        # Split result
        new_node1, new_node2 = result.split_(node1_axes=['left', 'input_0'],
                                             node2_axes=['input_1', 'right'])

        assert new_node1.shape == (10, 2, 5, 10)
        assert new_node1['batch'].size() == 10
        assert new_node1['left'].size() == 2
        assert new_node1['input'].size() == 5
        assert new_node1['split'].size() == 10

        assert new_node2.shape == (10, 10, 5, 3)
        assert new_node2['batch'].size() == 10
        assert new_node2['split'].size() == 10
        assert new_node2['input'].size() == 5
        assert new_node2['right'].size() == 3

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 3
        assert len(net.resultant_nodes) == 0
        assert result.network != net

    def test_split_paramnode(self):
        node = tk.ParamNode(shape=(10, 7, 5, 4),
                            axes_names=('left', 'right', 'left', 'right'),
                            init_method='randn')
        net = node.network

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        # Split result
        node1, node2 = node.split(node1_axes=['left_0', 'left_1'],
                                  node2_axes=['right_0', 'right_1'])

        assert node1.shape == (10, 5, 28)
        assert node2.shape == (28, 7, 4)

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 2

        assert net.edges == node.edges

    def test_split_paramnode_in_place(self):
        node = tk.ParamNode(shape=(10, 7, 5, 4),
                            axes_names=('left', 'right', 'left', 'right'),
                            init_method='randn')
        net = node.network

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        # Split result
        node1, node2 = node.split_(node1_axes=['left_0', 'left_1'],
                                   node2_axes=['right_0', 'right_1'])

        assert node1.shape == (10, 5, 28)
        assert node2.shape == (28, 7, 4)

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        assert net.edges == node1.edges[:-1] + node2.edges[1:]

    def test_split_paramnode_with_trace(self):
        node = tk.ParamNode(shape=(10, 7, 10, 7),
                            axes_names=('left', 'right', 'left', 'right'),
                            init_method='randn')
        node['left_0'] ^ node['left_1']
        node['right_0'] ^ node['right_1']
        net = node.network

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        # Split result
        node1, node2 = node.split(node1_axes=['left_0', 'right_0'],
                                  node2_axes=['left_1', 'right_1'])

        assert node1.shape == (10, 7, 70)
        assert node2.shape == (70, 10, 7)

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 2

        assert net.edges == []

    def test_split_paramnode_with_trace_in_node1(self):
        node = tk.ParamNode(shape=(10, 10, 7, 7),
                            axes_names=('left', 'right', 'left', 'right'),
                            init_method='randn')
        node['left_0'] ^ node['right_0']
        net = node.network

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        # Split result
        node1, node2 = node.split(node1_axes=['left_0', 'right_0'],
                                  node2_axes=['left_1', 'right_1'])

        assert node1.shape == (10, 10, 49)
        assert node2.shape == (49, 7, 7)

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 2

        assert net.edges == [node['left_1'], node['right_1']]

    def test_split_paramnode_with_trace_inplace(self):
        node = tk.ParamNode(shape=(10, 7, 10, 7),
                            axes_names=('left', 'right', 'left', 'right'),
                            init_method='randn')
        node['left_0'] ^ node['left_1']
        node['right_0'] ^ node['right_1']
        net = node.network

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        # Split result
        node1, node2 = node.split_(node1_axes=['left_0', 'right_0'],
                                   node2_axes=['left_1', 'right_1'])

        assert node1.shape == (10, 7, 70)
        assert node2.shape == (70, 10, 7)

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        assert net.edges == []

    def test_split_paramnode_with_trace_in_node1_inplace(self):
        node = tk.ParamNode(shape=(10, 10, 7, 7),
                            axes_names=('left', 'right', 'left', 'right'),
                            init_method='randn')
        node['left_0'] ^ node['right_0']
        net = node.network

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        # Split result
        node1, node2 = node.split_(node1_axes=['left_0', 'right_0'],
                                   node2_axes=['left_1', 'right_1'])

        assert node1.shape == (10, 10, 49)
        assert node2.shape == (49, 7, 7)

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        assert net.edges == [node2['left'], node2['right']]


class TestSplitSVDR:  # MARK: TestSplitSVDR

    def test_split_contracted_node(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(10, 2, 5, 4),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(10, 4, 5, 3),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node2',
                        init_method='randn',
                        network=net)
        edge = node1[3] ^ node2[1]
        result = node1 @ node2

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 1
        assert node1.successors['contract_edges'][(None, node1, node2)].child == result

        # Split result
        new_node1, new_node2 = result.split(node1_axes=['left', 'input_0'],
                                            node2_axes=['input_1', 'right'],
                                            mode='svdr')

        assert new_node1.shape == (10, 2, 5, 10)
        assert new_node1['batch'].size() == 10
        assert new_node1['left'].size() == 2
        assert new_node1['input'].size() == 5
        assert new_node1['split'].size() == 10

        assert new_node2.shape == (10, 10, 5, 3)
        assert new_node2['batch'].size() == 10
        assert new_node2['split'].size() == 10
        assert new_node2['input'].size() == 5
        assert new_node2['right'].size() == 3

        assert len(net.nodes) == 5
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 3
        assert result.successors['split'][(result,
                                           tuple(['left', 'input_0']),
                                           tuple(['input_1', 'right']),
                                           'svdr',
                                           'left',
                                           None,
                                           None,
                                           None,
                                           None,
                                           None)].child == [new_node1, new_node2]

        assert net.edges == [node1['left'], node1['input'],
                             node2['input'], node2['right']]

        # If a split node is deleted (or just the split edge is
        # disconnected), the neighbour node's split edge joins the
        # network's set of edges. This is something people shouldn't do
        net.delete_node(new_node1)
        assert net.edges == [node1['left'], node1['input'],
                             node2['input'], node2['right'],
                             new_node2['split']]

        net.delete_node(new_node2)
        assert net.edges == [node1['left'], node1['input'],
                             node2['input'], node2['right']]

    def test_split_contracted_node_disordered_axes(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(10, 2, 20, 5, 4),
                        axes_names=('batch1', 'left', 'batch2',
                                    'input', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(20, 4, 5, 3, 10),
                        axes_names=('batch2', 'left', 'input',
                                    'right', 'batch1'),
                        name='node2',
                        init_method='randn',
                        network=net)
        edge = node1['right'] ^ node2['left']
        result = node1 @ node2

        assert result.edges == [node1['batch1'], node1['batch2'],
                                node1['left'], node1['input'],
                                node2['input'], node2['right']]

        # Split result
        new_node1, new_node2 = result.split(node1_axes=['input_0', 'left'],
                                            node2_axes=[
                                                'right', 'batch2', 'input_1'],
                                            mode='svdr')

        assert new_node1.shape == (10, 5, 2, 10)
        assert new_node1.axes_names == ['batch1', 'input', 'left', 'split']

        assert new_node2.shape == (10, 10, 3, 20, 5)
        assert new_node2.axes_names == [
            'batch1', 'split', 'right', 'batch2', 'input']

    @pytest.mark.parametrize('node_cls', [tk.Node, tk.ParamNode],
                             ids=['node', 'paramnode'])
    @pytest.mark.parametrize(
        'kwargs, expected_rank, low_rank_tensor_fn, low_rank_expected_rank',
        [
            ({'rank': 7}, 7, None, 7),
            ({'cutoff': 0.4}, 6, _split_cutoff_low_rank_tensor, 3),
            ({'atol': 1.0}, 9, _split_rank_low_rank_tensor, 1),
            ({'rtol': 0.2}, 8, _split_rank_low_rank_tensor, 1),
            ({'cum_percentage': 0.9}, 9, _split_rank_low_rank_tensor, 1),
        ],
        ids=['rank', 'cutoff', 'atol', 'rtol', 'cum_percentage'],
    )
    def test_split_contracted_node_truncation_criterion(self,
                                                        node_cls,
                                                        kwargs,
                                                        expected_rank,
                                                        low_rank_tensor_fn,
                                                        low_rank_expected_rank):
        net = tk.TensorNetwork()
        node1 = node_cls(shape=(10, 2, 5, 4),
                         axes_names=('batch', 'left', 'input', 'right'),
                         name='node1',
                         init_method='randn',
                         network=net)
        node2 = node_cls(shape=(10, 4, 5, 3),
                         axes_names=('batch', 'left', 'input', 'right'),
                         name='node2',
                         init_method='randn',
                         network=net)
        edge = node1[3] ^ node2[1]
        result = node1 @ node2

        if 'cutoff' in kwargs:
            result._unrestricted_set_tensor(_split_cutoff_high_rank_tensor())
        elif any(key in kwargs for key in ('atol', 'rtol', 'cum_percentage')):
            result._unrestricted_set_tensor(_split_rank_high_rank_tensor())

        new_node1, new_node2 = result.split(node1_axes=['left', 'input_0'],
                                            node2_axes=['input_1', 'right'],
                                            mode='svdr',
                                            **kwargs)

        assert new_node1.shape == (10, 2, 5, expected_rank)
        assert new_node1['batch'].size() == 10
        assert new_node1['left'].size() == 2
        assert new_node1['input'].size() == 5
        assert new_node1['split'].size() == expected_rank

        assert new_node2.shape == (10, expected_rank, 5, 3)
        assert new_node2['batch'].size() == 10
        assert new_node2['split'].size() == expected_rank
        assert new_node2['input'].size() == 5
        assert new_node2['right'].size() == 3

        if low_rank_tensor_fn is not None:
            result._unrestricted_set_tensor(low_rank_tensor_fn())

        new_node1, new_node2 = result.split(node1_axes=['left', 'input_0'],
                                            node2_axes=['input_1', 'right'],
                                            mode='svdr',
                                            **kwargs)

        assert new_node1.shape == (10, 2, 5, low_rank_expected_rank)
        assert new_node2.shape == (10, low_rank_expected_rank, 5, 3)

    def test_split_contracted_node_paramnode_cum_percentage(self):
        net = tk.TensorNetwork()
        node1 = tk.ParamNode(shape=(10, 2, 5, 4),
                             axes_names=('batch', 'left', 'input', 'right'),
                             name='node1',
                             init_method='randn',
                             network=net)
        node2 = tk.ParamNode(shape=(10, 4, 5, 3),
                             axes_names=('batch', 'left', 'input', 'right'),
                             name='node2',
                             init_method='randn',
                             network=net)
        edge = node1[3] ^ node2[1]
        result = node1 @ node2

        high_rank_tensor = torch.eye(10, 15).expand(
            10, 10, 15).reshape(10, 2, 5, 5, 3)
        result._unrestricted_set_tensor(high_rank_tensor)

        # Split result
        new_node1, new_node2 = result.split(node1_axes=['left', 'input_0'],
                                            node2_axes=['input_1', 'right'],
                                            mode='svdr',
                                            cum_percentage=0.9)

        assert new_node1.shape == (10, 2, 5, 9)
        assert new_node1['batch'].size() == 10
        assert new_node1['left'].size() == 2
        assert new_node1['input'].size() == 5
        assert new_node1['split'].size() == 9

        assert new_node2.shape == (10, 9, 5, 3)
        assert new_node2['batch'].size() == 10
        assert new_node2['split'].size() == 9
        assert new_node2['input'].size() == 5
        assert new_node2['right'].size() == 3

        # Repeat operation with low rank tensor
        low_rank_tensor = torch.zeros(10, 15)
        low_rank_tensor[0, 0] = 1.
        low_rank_tensor = low_rank_tensor.expand(
            10, 10, 15).reshape(10, 2, 5, 5, 3)
        result._unrestricted_set_tensor(low_rank_tensor)

        new_node1, new_node2 = result.split(node1_axes=['left', 'input_0'],
                                            node2_axes=['input_1', 'right'],
                                            mode='svdr',
                                            cum_percentage=0.9)

        # When using cum_percentage, if the tensor rank changes,
        # the dimension of the split edge changes with it
        assert new_node1.shape == (10, 2, 5, 1)
        assert new_node2.shape == (10, 1, 5, 3)
        
    def test_split_contracted_node_rank_cum_percentage_cutoff(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(10, 2, 5, 4),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(10, 4, 5, 3),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node2',
                        init_method='randn',
                        network=net)
        edge = node1[3] ^ node2[1]
        result = node1 @ node2

        tensor = torch.zeros(10, 15)
        tensor[:10, :10] = torch.diag(
            torch.tensor([1., .9, .8, .7, .6, .5, .4, .3, .2, .1]))
        tensor = tensor.expand(
            10, 10, 15).reshape(10, 2, 5, 5, 3)
        result._unrestricted_set_tensor(tensor)

        # Split result
        # If several options are specified, the rank will be the one that
        # fulfills all of them, that is, the minimum rank
        new_node1, new_node2 = result.split(node1_axes=['left', 'input_0'],
                                            node2_axes=['input_1', 'right'],
                                        mode='svdr',
                                        rank=5, # rank = 5
                                        cum_percentage=0.9, # rank = 6
                                        cutoff=0.4) # rank = 6

        assert new_node1.shape == (10, 2, 5, 5)
        assert new_node2.shape == (10, 5, 5, 3)

        # Repeat operation changing restrictions
        new_node1, new_node2 = result.split(node1_axes=['left', 'input_0'],
                                            node2_axes=['input_1', 'right'],
                                        mode='svdr',
                                        rank=10, # rank = 10
                                        cum_percentage=0.9, # rank = 6
                                        cutoff=0.4) # rank = 6
        
        assert new_node1.shape == (10, 2, 5, 6)
        assert new_node2.shape == (10, 6, 5, 3)
        
        # Repeat operation changing restrictions
        new_node1, new_node2 = result.split(node1_axes=['left', 'input_0'],
                                            node2_axes=['input_1', 'right'],
                                        mode='svdr',
                                        rank=10, # rank = 10
                                        cum_percentage=0.9, # rank = 6
                                        cutoff=0.1) # rank = 9

        assert new_node1.shape == (10, 2, 5, 6)
        assert new_node2.shape == (10, 6, 5, 3)
    
    def test_split_contracted_complex_node(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(10, 2, 5, 4),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node1',
                        init_method='randn',
                        dtype=torch.complex64,
                        network=net)
        node2 = tk.Node(shape=(10, 4, 5, 3),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node2',
                        init_method='randn',
                        dtype=torch.complex64,
                        network=net)
        edge = node1[3] ^ node2[1]
        result = node1 @ node2

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 1
        assert node1.successors['contract_edges'][(None, node1, node2)].child == result

        # Split result
        new_node1, new_node2 = result.split(node1_axes=['left', 'input_0'],
                                            node2_axes=['input_1', 'right'],
                                            mode='svdr')

        assert new_node1.shape == (10, 2, 5, 10)
        assert new_node1['batch'].size() == 10
        assert new_node1['left'].size() == 2
        assert new_node1['input'].size() == 5
        assert new_node1['split'].size() == 10

        assert new_node2.shape == (10, 10, 5, 3)
        assert new_node2['batch'].size() == 10
        assert new_node2['split'].size() == 10
        assert new_node2['input'].size() == 5
        assert new_node2['right'].size() == 3

        assert len(net.nodes) == 5
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 3
        assert result.successors['split'][(result,
                                           tuple(['left', 'input_0']),
                                           tuple(['input_1', 'right']),
                                           'svdr',
                                           'left',
                                           None,
                                           None,
                                           None,
                                           None,
                                           None)].child == [new_node1, new_node2]

        assert net.edges == [node1['left'], node1['input'],
                             node2['input'], node2['right']]

    def test_split_in_place(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(10, 2, 5, 4),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(10, 4, 5, 3),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node2',
                        init_method='randn',
                        network=net)
        node3 = tk.Node(shape=(10, 3, 5, 7),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node3',
                        init_method='randn',
                        network=net)
        edge = node1['right'] ^ node2['left']
        node2['right'] ^ node3['left']

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 3
        assert len(net.resultant_nodes) == 0

        result = node1.contract_between_(node2)

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0
        assert node1.network != net
        assert node2.network != net

        # Split result
        new_node1, new_node2 = result.split_(node1_axes=['left', 'input_0'],
                                             node2_axes=['input_1', 'right'],
                                             mode='svdr')

        assert new_node1.shape == (10, 2, 5, 10)
        assert new_node1['batch'].size() == 10
        assert new_node1['left'].size() == 2
        assert new_node1['input'].size() == 5
        assert new_node1['split'].size() == 10

        assert new_node2.shape == (10, 10, 5, 3)
        assert new_node2['batch'].size() == 10
        assert new_node2['split'].size() == 10
        assert new_node2['input'].size() == 5
        assert new_node2['right'].size() == 3

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 3
        assert len(net.resultant_nodes) == 0
        assert result.network != net

    def test_split_paramnode(self):
        node = tk.ParamNode(shape=(10, 7, 5, 4),
                            axes_names=('left', 'right', 'left', 'right'),
                            init_method='randn')
        net = node.network

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        # Split result
        node1, node2 = node.split(node1_axes=['left_0', 'left_1'],
                                  node2_axes=['right_0', 'right_1'],
                                  mode='svdr')

        assert node1.shape == (10, 5, 28)
        assert node2.shape == (28, 7, 4)

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 2

        assert net.edges == node.edges

    def test_split_paramnode_in_place(self):
        node = tk.ParamNode(shape=(10, 7, 5, 4),
                            axes_names=('left', 'right', 'left', 'right'),
                            init_method='randn')
        net = node.network

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        # Split result
        node1, node2 = node.split_(node1_axes=['left_0', 'left_1'],
                                   node2_axes=['right_0', 'right_1'],
                                   mode='svdr')

        assert node1.shape == (10, 5, 28)
        assert node2.shape == (28, 7, 4)

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        assert net.edges == node1.edges[:-1] + node2.edges[1:]

    def test_split_paramnode_with_trace(self):
        node = tk.ParamNode(shape=(10, 7, 10, 7),
                            axes_names=('left', 'right', 'left', 'right'),
                            init_method='randn')
        node['left_0'] ^ node['left_1']
        node['right_0'] ^ node['right_1']
        net = node.network

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        # Split result
        node1, node2 = node.split(node1_axes=['left_0', 'right_0'],
                                  node2_axes=['left_1', 'right_1'],
                                  mode='svdr')

        assert node1.shape == (10, 7, 70)
        assert node2.shape == (70, 10, 7)

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 2

        assert net.edges == []

    def test_split_paramnode_with_trace_in_node1(self):
        node = tk.ParamNode(shape=(10, 10, 7, 7),
                            axes_names=('left', 'right', 'left', 'right'),
                            init_method='randn')
        node['left_0'] ^ node['right_0']
        net = node.network

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        # Split result
        node1, node2 = node.split(node1_axes=['left_0', 'right_0'],
                                  node2_axes=['left_1', 'right_1'],
                                  mode='svdr')

        assert node1.shape == (10, 10, 49)
        assert node2.shape == (49, 7, 7)

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 2

        assert net.edges == [node['left_1'], node['right_1']]

    def test_split_paramnode_with_trace_inplace(self):
        node = tk.ParamNode(shape=(10, 7, 10, 7),
                            axes_names=('left', 'right', 'left', 'right'),
                            init_method='randn')
        node['left_0'] ^ node['left_1']
        node['right_0'] ^ node['right_1']
        net = node.network

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        # Split result
        node1, node2 = node.split_(node1_axes=['left_0', 'right_0'],
                                   node2_axes=['left_1', 'right_1'],
                                   mode='svdr')

        assert node1.shape == (10, 7, 70)
        assert node2.shape == (70, 10, 7)

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        assert net.edges == []

    def test_split_paramnode_with_trace_in_node1_inplace(self):
        node = tk.ParamNode(shape=(10, 10, 7, 7),
                            axes_names=('left', 'right', 'left', 'right'),
                            init_method='randn')
        node['left_0'] ^ node['right_0']
        net = node.network

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        # Split result
        node1, node2 = node.split_(node1_axes=['left_0', 'right_0'],
                                   node2_axes=['left_1', 'right_1'],
                                   mode='svdr')

        assert node1.shape == (10, 10, 49)
        assert node2.shape == (49, 7, 7)

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        assert net.edges == [node2['left'], node2['right']]


class TestSplitQR:  # MARK: TestSplitQR

    def test_split_contracted_node(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(10, 2, 5, 4),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(10, 4, 5, 3),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node2',
                        init_method='randn',
                        network=net)
        edge = node1[3] ^ node2[1]
        result = node1 @ node2

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 1
        assert node1.successors['contract_edges'][(None, node1, node2)].child == result

        # Split result
        new_node1, new_node2 = result.split(node1_axes=['left', 'input_0'],
                                            node2_axes=['input_1', 'right'],
                                            mode='qr')

        assert new_node1.shape == (10, 2, 5, 10)
        assert new_node1['batch'].size() == 10
        assert new_node1['left'].size() == 2
        assert new_node1['input'].size() == 5
        assert new_node1['split'].size() == 10

        assert new_node2.shape == (10, 10, 5, 3)
        assert new_node2['batch'].size() == 10
        assert new_node2['split'].size() == 10
        assert new_node2['input'].size() == 5
        assert new_node2['right'].size() == 3

        assert len(net.nodes) == 5
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 3
        assert result.successors['split'][(result,
                                           tuple(['left', 'input_0']),
                                           tuple(['input_1', 'right']),
                                           'qr',
                                           'left',
                                           None,
                                           None,
                                           None,
                                           None,
                                           None)].child == [new_node1, new_node2]

        assert net.edges == [node1['left'], node1['input'],
                             node2['input'], node2['right']]

        # If a split node is deleted (or just the split edge is
        # disconnected), the neighbour node's split edge joins the
        # network's set of edges. This is something people shouldn't do
        net.delete_node(new_node1)
        assert net.edges == [node1['left'], node1['input'],
                             node2['input'], node2['right'],
                             new_node2['split']]

        net.delete_node(new_node2)
        assert net.edges == [node1['left'], node1['input'],
                             node2['input'], node2['right']]

    def test_split_contracted_node_disordered_axes(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(10, 2, 20, 5, 4),
                        axes_names=('batch1', 'left', 'batch2',
                                    'input', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(20, 4, 5, 3, 10),
                        axes_names=('batch2', 'left', 'input',
                                    'right', 'batch1'),
                        name='node2',
                        init_method='randn',
                        network=net)
        edge = node1['right'] ^ node2['left']
        result = node1 @ node2

        assert result.edges == [node1['batch1'], node1['batch2'],
                                node1['left'], node1['input'],
                                node2['input'], node2['right']]

        # Split result
        new_node1, new_node2 = result.split(node1_axes=['input_0', 'left'],
                                            node2_axes=[
                                                'right', 'batch2', 'input_1'],
                                            mode='qr')

        assert new_node1.shape == (10, 5, 2, 10)
        assert new_node1.axes_names == ['batch1', 'input', 'left', 'split']

        assert new_node2.shape == (10, 10, 3, 20, 5)
        assert new_node2.axes_names == [
            'batch1', 'split', 'right', 'batch2', 'input']

    def test_split_in_place(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(10, 2, 5, 4),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(10, 4, 5, 3),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node2',
                        init_method='randn',
                        network=net)
        node3 = tk.Node(shape=(10, 3, 5, 7),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node3',
                        init_method='randn',
                        network=net)
        edge = node1['right'] ^ node2['left']
        node2['right'] ^ node3['left']

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 3
        assert len(net.resultant_nodes) == 0

        result = node1.contract_between_(node2)

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0
        assert node1.network != net
        assert node2.network != net

        # Split result
        new_node1, new_node2 = result.split_(node1_axes=['left', 'input_0'],
                                             node2_axes=['input_1', 'right'],
                                             mode='qr')

        assert new_node1.shape == (10, 2, 5, 10)
        assert new_node1['batch'].size() == 10
        assert new_node1['left'].size() == 2
        assert new_node1['input'].size() == 5
        assert new_node1['split'].size() == 10

        assert new_node2.shape == (10, 10, 5, 3)
        assert new_node2['batch'].size() == 10
        assert new_node2['split'].size() == 10
        assert new_node2['input'].size() == 5
        assert new_node2['right'].size() == 3

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 3
        assert len(net.resultant_nodes) == 0
        assert result.network != net

    def test_split_paramnode(self):
        node = tk.ParamNode(shape=(10, 7, 5, 4),
                            axes_names=('left', 'right', 'left', 'right'),
                            init_method='randn')
        net = node.network

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        # Split result
        node1, node2 = node.split(node1_axes=['left_0', 'left_1'],
                                  node2_axes=['right_0', 'right_1'],
                                  mode='qr')

        assert node1.shape == (10, 5, 28)
        assert node2.shape == (28, 7, 4)

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 2

        assert net.edges == node.edges

    def test_split_paramnode_in_place(self):
        node = tk.ParamNode(shape=(10, 7, 5, 4),
                            axes_names=('left', 'right', 'left', 'right'),
                            init_method='randn')
        net = node.network

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        # Split result
        node1, node2 = node.split_(node1_axes=['left_0', 'left_1'],
                                   node2_axes=['right_0', 'right_1'],
                                   mode='qr')

        assert node1.shape == (10, 5, 28)
        assert node2.shape == (28, 7, 4)

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        assert net.edges == node1.edges[:-1] + node2.edges[1:]

    def test_split_paramnode_with_trace(self):
        node = tk.ParamNode(shape=(10, 7, 10, 7),
                            axes_names=('left', 'right', 'left', 'right'),
                            init_method='randn')
        node['left_0'] ^ node['left_1']
        node['right_0'] ^ node['right_1']
        net = node.network

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        # Split result
        node1, node2 = node.split(node1_axes=['left_0', 'right_0'],
                                  node2_axes=['left_1', 'right_1'],
                                  mode='qr')

        assert node1.shape == (10, 7, 70)
        assert node2.shape == (70, 10, 7)

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 2

        assert net.edges == []

    def test_split_paramnode_with_trace_in_node1(self):
        node = tk.ParamNode(shape=(10, 10, 7, 7),
                            axes_names=('left', 'right', 'left', 'right'),
                            init_method='randn')
        node['left_0'] ^ node['right_0']
        net = node.network

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        # Split result
        node1, node2 = node.split(node1_axes=['left_0', 'right_0'],
                                  node2_axes=['left_1', 'right_1'],
                                  mode='qr')

        assert node1.shape == (10, 10, 49)
        assert node2.shape == (49, 7, 7)

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 2

        assert net.edges == [node['left_1'], node['right_1']]

    def test_split_paramnode_with_trace_inplace(self):
        node = tk.ParamNode(shape=(10, 7, 10, 7),
                            axes_names=('left', 'right', 'left', 'right'),
                            init_method='randn')
        node['left_0'] ^ node['left_1']
        node['right_0'] ^ node['right_1']
        net = node.network

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        # Split result
        node1, node2 = node.split_(node1_axes=['left_0', 'right_0'],
                                   node2_axes=['left_1', 'right_1'],
                                   mode='qr')

        assert node1.shape == (10, 7, 70)
        assert node2.shape == (70, 10, 7)

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        assert net.edges == []

    def test_split_paramnode_with_trace_in_node1_inplace(self):
        node = tk.ParamNode(shape=(10, 10, 7, 7),
                            axes_names=('left', 'right', 'left', 'right'),
                            init_method='randn')
        node['left_0'] ^ node['right_0']
        net = node.network

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        # Split result
        node1, node2 = node.split_(node1_axes=['left_0', 'right_0'],
                                   node2_axes=['left_1', 'right_1'],
                                   mode='qr')

        assert node1.shape == (10, 10, 49)
        assert node2.shape == (49, 7, 7)

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        assert net.edges == [node2['left'], node2['right']]


class TestSplitRQ:  # MARK: TestSplitRQ

    def test_split_contracted_node(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(10, 2, 5, 4),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(10, 4, 5, 3),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node2',
                        init_method='randn',
                        network=net)
        edge = node1[3] ^ node2[1]
        result = node1 @ node2

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 1
        assert node1.successors['contract_edges'][(None, node1, node2)].child == result

        # Split result
        new_node1, new_node2 = result.split(node1_axes=['left', 'input_0'],
                                            node2_axes=['input_1', 'right'],
                                            mode='rq')

        assert new_node1.shape == (10, 2, 5, 10)
        assert new_node1['batch'].size() == 10
        assert new_node1['left'].size() == 2
        assert new_node1['input'].size() == 5
        assert new_node1['split'].size() == 10

        assert new_node2.shape == (10, 10, 5, 3)
        assert new_node2['batch'].size() == 10
        assert new_node2['split'].size() == 10
        assert new_node2['input'].size() == 5
        assert new_node2['right'].size() == 3

        assert len(net.nodes) == 5
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 3
        assert result.successors['split'][(result,
                                           tuple(['left', 'input_0']),
                                           tuple(['input_1', 'right']),
                                           'rq',
                                           'left',
                                           None,
                                           None,
                                           None,
                                           None,
                                           None)].child == [new_node1, new_node2]

        assert net.edges == [node1['left'], node1['input'],
                             node2['input'], node2['right']]

        # If a split node is deleted (or just the split edge is
        # disconnected), the neighbour node's split edge joins the
        # network's set of edges. This is something people shouldn't do
        net.delete_node(new_node1)
        assert net.edges == [node1['left'], node1['input'],
                             node2['input'], node2['right'],
                             new_node2['split']]

        net.delete_node(new_node2)
        assert net.edges == [node1['left'], node1['input'],
                             node2['input'], node2['right']]

    def test_split_contracted_node_disordered_axes(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(10, 2, 20, 5, 4),
                        axes_names=('batch1', 'left', 'batch2',
                                    'input', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(20, 4, 5, 3, 10),
                        axes_names=('batch2', 'left', 'input',
                                    'right', 'batch1'),
                        name='node2',
                        init_method='randn',
                        network=net)
        edge = node1['right'] ^ node2['left']
        result = node1 @ node2

        assert result.edges == [node1['batch1'], node1['batch2'],
                                node1['left'], node1['input'],
                                node2['input'], node2['right']]

        # Split result
        new_node1, new_node2 = result.split(node1_axes=['input_0', 'left'],
                                            node2_axes=[
                                                'right', 'batch2', 'input_1'],
                                            mode='rq')

        assert new_node1.shape == (10, 5, 2, 10)
        assert new_node1.axes_names == ['batch1', 'input', 'left', 'split']

        assert new_node2.shape == (10, 10, 3, 20, 5)
        assert new_node2.axes_names == [
            'batch1', 'split', 'right', 'batch2', 'input']

    def test_split_in_place(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(10, 2, 5, 4),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(10, 4, 5, 3),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node2',
                        init_method='randn',
                        network=net)
        node3 = tk.Node(shape=(10, 3, 5, 7),
                        axes_names=('batch', 'left', 'input', 'right'),
                        name='node3',
                        init_method='randn',
                        network=net)
        edge = node1['right'] ^ node2['left']
        node2['right'] ^ node3['left']

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 3
        assert len(net.resultant_nodes) == 0

        result = node1.contract_between_(node2)

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0
        assert node1.network != net
        assert node2.network != net

        # Split result
        new_node1, new_node2 = result.split_(node1_axes=['left', 'input_0'],
                                             node2_axes=['input_1', 'right'],
                                             mode='rq')

        assert new_node1.shape == (10, 2, 5, 10)
        assert new_node1['batch'].size() == 10
        assert new_node1['left'].size() == 2
        assert new_node1['input'].size() == 5
        assert new_node1['split'].size() == 10

        assert new_node2.shape == (10, 10, 5, 3)
        assert new_node2['batch'].size() == 10
        assert new_node2['split'].size() == 10
        assert new_node2['input'].size() == 5
        assert new_node2['right'].size() == 3

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 3
        assert len(net.resultant_nodes) == 0
        assert result.network != net

    def test_split_paramnode(self):
        node = tk.ParamNode(shape=(10, 7, 5, 4),
                            axes_names=('left', 'right', 'left', 'right'),
                            init_method='randn')
        net = node.network

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        # Split result
        node1, node2 = node.split(node1_axes=['left_0', 'left_1'],
                                  node2_axes=['right_0', 'right_1'],
                                  mode='rq')

        assert node1.shape == (10, 5, 28)
        assert node2.shape == (28, 7, 4)

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 2

        assert net.edges == node.edges

    def test_split_paramnode_in_place(self):
        node = tk.ParamNode(shape=(10, 7, 5, 4),
                            axes_names=('left', 'right', 'left', 'right'),
                            init_method='randn')
        net = node.network

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        # Split result
        node1, node2 = node.split_(node1_axes=['left_0', 'left_1'],
                                   node2_axes=['right_0', 'right_1'],
                                   mode='rq')

        assert node1.shape == (10, 5, 28)
        assert node2.shape == (28, 7, 4)

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        assert net.edges == node1.edges[:-1] + node2.edges[1:]

    def test_split_paramnode_with_trace(self):
        node = tk.ParamNode(shape=(10, 7, 10, 7),
                            axes_names=('left', 'right', 'left', 'right'),
                            init_method='randn')
        node['left_0'] ^ node['left_1']
        node['right_0'] ^ node['right_1']
        net = node.network

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        # Split result
        node1, node2 = node.split(node1_axes=['left_0', 'right_0'],
                                  node2_axes=['left_1', 'right_1'],
                                  mode='rq')

        assert node1.shape == (10, 7, 70)
        assert node2.shape == (70, 10, 7)

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 2

        assert net.edges == []

    def test_split_paramnode_with_trace_in_node1(self):
        node = tk.ParamNode(shape=(10, 10, 7, 7),
                            axes_names=('left', 'right', 'left', 'right'),
                            init_method='randn')
        node['left_0'] ^ node['right_0']
        net = node.network

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        # Split result
        node1, node2 = node.split(node1_axes=['left_0', 'right_0'],
                                  node2_axes=['left_1', 'right_1'],
                                  mode='rq')

        assert node1.shape == (10, 10, 49)
        assert node2.shape == (49, 7, 7)

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 2

        assert net.edges == [node['left_1'], node['right_1']]

    def test_split_paramnode_with_trace_inplace(self):
        node = tk.ParamNode(shape=(10, 7, 10, 7),
                            axes_names=('left', 'right', 'left', 'right'),
                            init_method='randn')
        node['left_0'] ^ node['left_1']
        node['right_0'] ^ node['right_1']
        net = node.network

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        # Split result
        node1, node2 = node.split_(node1_axes=['left_0', 'right_0'],
                                   node2_axes=['left_1', 'right_1'],
                                   mode='rq')

        assert node1.shape == (10, 7, 70)
        assert node2.shape == (70, 10, 7)

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        assert net.edges == []

    def test_split_paramnode_with_trace_in_node1_inplace(self):
        node = tk.ParamNode(shape=(10, 10, 7, 7),
                            axes_names=('left', 'right', 'left', 'right'),
                            init_method='randn')
        node['left_0'] ^ node['right_0']
        net = node.network

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        # Split result
        node1, node2 = node.split_(node1_axes=['left_0', 'right_0'],
                                   node2_axes=['left_1', 'right_1'],
                                   mode='rq')

        assert node1.shape == (10, 10, 49)
        assert node2.shape == (49, 7, 7)

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        assert net.edges == [node2['left'], node2['right']]


class TestSVD:  # MARK: TestSVD

    @pytest.fixture
    def setup(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        network=net,
                        init_method='randn')
        node2 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node2',
                        network=net,
                        init_method='randn')

        edge = node1['right'] ^ node2['left']
        return net, edge, node1

    def test_svd_edge_rank_inplace(self, setup):
        net, edge, node1 = setup
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        new_node1, new_node2 = node1['right'].svd_(rank=2)

        assert tk.utils.erase_enum(new_node1.name) == \
               tk.utils.erase_enum(edge.node1.name)
        assert tk.utils.erase_enum(new_node2.name) == \
               tk.utils.erase_enum(edge.node2.name)
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert new_node1.shape == (3, 5, 2)
        assert new_node2.shape == (2, 5, 3)
        assert new_node1['right'].size() == 2

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

    def test_svd_batch_edge_rank_inplace(self, setup):
        net, edge, node1 = setup

        edge.node1.get_axis('input').name = 'batch'
        edge.node2.get_axis('input').name = 'batch'

        assert edge.node1['batch'].is_batch()
        assert edge.node2['batch'].is_batch()

        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        new_node1, new_node2 = node1['right'].svd_(rank=2)

        assert tk.utils.erase_enum(new_node1.name) == \
               tk.utils.erase_enum(edge.node1.name)
        assert tk.utils.erase_enum(new_node2.name) == \
               tk.utils.erase_enum(edge.node2.name)
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert new_node1.shape == (3, 5, 2)
        assert new_node2.shape == (2, 5, 3)
        assert new_node1['right'].size() == 2

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

    def test_svd_edge_cum_percentage_inplace(self, setup):
        net, edge, node1 = setup
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        tensor1 = torch.eye(15, 3).reshape(3, 5, 3)
        edge.node1.tensor = tensor1

        tensor2 = torch.eye(3, 15).reshape(3, 5, 3)
        edge.node2.tensor = tensor2

        new_node1, new_node2 = node1['right'].svd_(cum_percentage=0.5)

        assert tk.utils.erase_enum(new_node1.name) == \
               tk.utils.erase_enum(edge.node1.name)
        assert tk.utils.erase_enum(new_node2.name) == \
               tk.utils.erase_enum(edge.node2.name)
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert new_node1.shape == (3, 5, 2)
        assert new_node2.shape == (2, 5, 3)
        assert new_node1['right'].size() == 2

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0
    
    def test_svd_edge_rank_inplace_trace(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        network=net,
                        init_method='randn')
        node2 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node2',
                        network=net,
                        init_method='randn')
        
        node1['left'] ^ node2['left']
        edge = node1['right'] ^ node2['right']
        
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        new_node1, new_node2 = node1['right'].svd_(rank=2)

        assert tk.utils.erase_enum(new_node1.name) == \
               tk.utils.erase_enum(edge.node1.name)
        assert tk.utils.erase_enum(new_node2.name) == \
               tk.utils.erase_enum(edge.node2.name)
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert new_node1.shape == (3, 5, 2)
        assert new_node2.shape == (3, 5, 2)
        assert new_node1['right'].size() == 2

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

    def test_svd_edge_rank_inplace_trace_to_itself(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        network=net,
                        init_method='randn')

        edge = node1['right'] ^ node1['left']
        
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3
        
        with pytest.raises(ValueError):
            new_node1, new_node2 = node1['right'].svd_(rank=2)

    def test_svd_edge_rank(self, setup):
        net, edge, node1 = setup
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0
        
        new_node1, new_node2 = node1['right'].svd(rank=2)
        
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert edge.node1.shape == (3, 5, 3)
        assert edge.node2.shape == (3, 5, 3)
        assert edge.size() == 3

        assert new_node1.shape == (3, 5, 2)
        assert new_node2.shape == (2, 5, 3)
        assert new_node1['right'].size() == 2

        assert len(net.nodes) == 5
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 3

        # Repeat operation
        new_node1, new_node2 = node1['right'].svd(rank=2)

    def test_svd_batch_edge_rank(self, setup):
        net, edge, node1 = setup

        edge.node1.get_axis('input').name = 'batch'
        edge.node2.get_axis('input').name = 'batch'

        assert edge.node1['batch'].is_batch()
        assert edge.node2['batch'].is_batch()

        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0
        
        new_node1, new_node2 = node1['right'].svd(rank=2)
        
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert edge.node1.shape == (3, 5, 3)
        assert edge.node2.shape == (3, 5, 3)
        assert edge.size() == 3

        assert new_node1.shape == (3, 5, 2)
        assert new_node2.shape == (2, 5, 3)
        assert new_node1['right'].size() == 2

        assert len(net.nodes) == 7
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 5

        # Repeat operation
        new_node1, new_node2 = node1['right'].svd(rank=2)

    def test_svd_edge_cum_percentage(self, setup):
        net, edge, node1 = setup
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        tensor1 = torch.eye(15, 3).reshape(3, 5, 3)
        edge.node1.tensor = tensor1

        tensor2 = torch.eye(3, 15).reshape(3, 5, 3)
        edge.node2.tensor = tensor2
        
        new_node1, new_node2 = node1['right'].svd(cum_percentage=0.5)
        
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert edge.node1.shape == (3, 5, 3)
        assert edge.node2.shape == (3, 5, 3)
        assert edge.size() == 3

        assert new_node1.shape == (3, 5, 2)
        assert new_node2.shape == (2, 5, 3)
        assert new_node1['right'].size() == 2

        assert len(net.nodes) == 5
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 3

        # Repeat operation
        new_node1, new_node2 = node1['right'].svd(cum_percentage=0.5)

    def test_svd_result_from_operation(self, setup):
        net, edge, node1 = setup
        node2 = net['node2']

        tensor1 = torch.eye(15, 3).reshape(3, 5, 3)
        node1.tensor = tensor1

        tensor2 = torch.eye(3, 15).reshape(3, 5, 3)
        node2.tensor = tensor2

        stacked = tk.stack([node1, node2])
        unbound = tk.unbind(stacked)

        contracted = unbound[0] @ unbound[1]
        new_node1, new_node2 = contracted.split(node1_axes=['left', 'input_0'],
                                                node2_axes=[
                                                    'input_1', 'right'],
                                                cum_percentage=0.5)
        new_node1.name = 'svd'
        new_node2.name = 'svd'
        new_node1.get_axis('split').name = 'right'
        new_node2.get_axis('split').name = 'left'

        assert new_node1.shape == (3, 5, 2)
        assert new_node2.shape == (2, 5, 3)
        assert new_node1['right'].size() == 2

        assert unbound[0].shape == (3, 5, 3)
        assert unbound[1].shape == (3, 5, 3)
        assert unbound[0]['right'].size() == 3

        assert node1.shape == (3, 5, 3)
        assert node2.shape == (3, 5, 3)
        assert node1['right'].size() == 3

        assert node1['right'] == unbound[0]['right']
        assert node1['right'] != new_node1['right']
    
    def test_svd_edge_rank_trace(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        network=net,
                        init_method='randn')
        node2 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node2',
                        network=net,
                        init_method='randn')
        
        node1['left'] ^ node2['left']
        edge = node1['right'] ^ node2['right']
        
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        new_node1, new_node2 = node1['right'].svd(rank=2)
        
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert new_node1.shape == (3, 5, 2)
        assert new_node2.shape == (3, 5, 2)
        assert new_node1['right'].size() == 2

        assert len(net.nodes) == 6
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 4

    def test_svd_edge_rank_trace_to_itself(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        network=net,
                        init_method='randn')

        edge = node1['right'] ^ node1['left']
        
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3
        
        with pytest.raises(ValueError):
            new_node1, new_node2 = node1['right'].svd(rank=2)


class TestSVDR:  # MARK: TestSVDR

    @pytest.fixture
    def setup(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        network=net,
                        init_method='randn')
        node2 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node2',
                        network=net,
                        init_method='randn')

        edge = node1['right'] ^ node2['left']
        return net, edge, node1

    def test_svdr_edge_rank_inplace(self, setup):
        net, edge, node1 = setup
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        new_node1, new_node2 = node1['right'].svdr_(rank=2)

        assert tk.utils.erase_enum(new_node1.name) == \
               tk.utils.erase_enum(edge.node1.name)
        assert tk.utils.erase_enum(new_node2.name) == \
               tk.utils.erase_enum(edge.node2.name)
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert new_node1.shape == (3, 5, 2)
        assert new_node2.shape == (2, 5, 3)
        assert new_node1['right'].size() == 2

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

    def test_svdr_batch_edge_rank_inplace(self, setup):
        net, edge, node1 = setup

        edge.node1.get_axis('input').name = 'batch'
        edge.node2.get_axis('input').name = 'batch'

        assert edge.node1['batch'].is_batch()
        assert edge.node2['batch'].is_batch()

        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        new_node1, new_node2 = node1['right'].svdr_(rank=2)

        assert tk.utils.erase_enum(new_node1.name) == \
               tk.utils.erase_enum(edge.node1.name)
        assert tk.utils.erase_enum(new_node2.name) == \
               tk.utils.erase_enum(edge.node2.name)
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert new_node1.shape == (3, 5, 2)
        assert new_node2.shape == (2, 5, 3)
        assert new_node1['right'].size() == 2

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

    def test_svdr_edge_cum_percentage_inplace(self, setup):
        net, edge, node1 = setup
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        tensor1 = torch.eye(15, 3).reshape(3, 5, 3)
        edge.node1.tensor = tensor1

        tensor2 = torch.eye(3, 15).reshape(3, 5, 3)
        edge.node2.tensor = tensor2

        new_node1, new_node2 = node1['right'].svdr_(cum_percentage=0.5)

        assert tk.utils.erase_enum(new_node1.name) == \
               tk.utils.erase_enum(edge.node1.name)
        assert tk.utils.erase_enum(new_node2.name) == \
               tk.utils.erase_enum(edge.node2.name)
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert new_node1.shape == (3, 5, 2)
        assert new_node2.shape == (2, 5, 3)
        assert new_node1['right'].size() == 2

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0
    
    def test_svdr_edge_rank_inplace_trace(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        network=net,
                        init_method='randn')
        node2 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node2',
                        network=net,
                        init_method='randn')
        
        node1['left'] ^ node2['left']
        edge = node1['right'] ^ node2['right']
        
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        new_node1, new_node2 = node1['right'].svdr_(rank=2)

        assert tk.utils.erase_enum(new_node1.name) == \
               tk.utils.erase_enum(edge.node1.name)
        assert tk.utils.erase_enum(new_node2.name) == \
               tk.utils.erase_enum(edge.node2.name)
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert new_node1.shape == (3, 5, 2)
        assert new_node2.shape == (3, 5, 2)
        assert new_node1['right'].size() == 2

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

    def test_svdr_edge_rank_inplace_trace_to_itself(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        network=net,
                        init_method='randn')

        edge = node1['right'] ^ node1['left']
        
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3
        
        with pytest.raises(ValueError):
            new_node1, new_node2 = node1['right'].svdr_(rank=2)

    def test_svdr_edge_rank(self, setup):
        net, edge, node1 = setup
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        new_node1, new_node2 = node1['right'].svdr(rank=2)
        
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert edge.node1.shape == (3, 5, 3)
        assert edge.node2.shape == (3, 5, 3)
        assert edge.size() == 3

        assert new_node1.shape == (3, 5, 2)
        assert new_node2.shape == (2, 5, 3)
        assert new_node1['right'].size() == 2

        assert len(net.nodes) == 5
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 3

        # Repeat operation
        new_node1, new_node2 = node1['right'].svdr(rank=2)

    def test_svdr_batch_edge_rank(self, setup):
        net, edge, node1 = setup

        edge.node1.get_axis('input').name = 'batch'
        edge.node2.get_axis('input').name = 'batch'

        assert edge.node1['batch'].is_batch()
        assert edge.node2['batch'].is_batch()

        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        new_node1, new_node2 = node1['right'].svdr(rank=2)
        
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert edge.node1.shape == (3, 5, 3)
        assert edge.node2.shape == (3, 5, 3)
        assert edge.size() == 3

        assert new_node1.shape == (3, 5, 2)
        assert new_node2.shape == (2, 5, 3)
        assert new_node1['right'].size() == 2

        assert len(net.nodes) == 7
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 5

        # Repeat operation
        new_node1, new_node2 = node1['right'].svdr(rank=2)

    def test_svdr_edge_cum_percentage(self, setup):
        net, edge, node1 = setup
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        tensor1 = torch.eye(15, 3).reshape(3, 5, 3)
        edge.node1.tensor = tensor1

        tensor2 = torch.eye(3, 15).reshape(3, 5, 3)
        edge.node2.tensor = tensor2

        new_node1, new_node2 = node1['right'].svd(cum_percentage=0.5)
        
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert edge.node1.shape == (3, 5, 3)
        assert edge.node2.shape == (3, 5, 3)
        assert edge.size() == 3

        assert new_node1.shape == (3, 5, 2)
        assert new_node2.shape == (2, 5, 3)
        assert new_node1['right'].size() == 2

        assert len(net.nodes) == 5
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 3

        # Repeat operation
        new_node1, new_node2 = node1['right'].svd(cum_percentage=0.5)

    def test_svdr_result_from_operation(self, setup):
        net, edge, node1 = setup
        node2 = net['node2']

        tensor1 = torch.eye(15, 3).reshape(3, 5, 3)
        node1.tensor = tensor1

        tensor2 = torch.eye(3, 15).reshape(3, 5, 3)
        node2.tensor = tensor2

        stacked = tk.stack([node1, node2])
        unbound = tk.unbind(stacked)

        contracted = unbound[0] @ unbound[1]
        new_node1, new_node2 = contracted.split(node1_axes=['left', 'input_0'],
                                                node2_axes=[
                                                    'input_1', 'right'],
                                                mode='svdr',
                                                cum_percentage=0.5)
        new_node1.name = 'svd'
        new_node2.name = 'svd'
        new_node1.get_axis('split').name = 'right'
        new_node2.get_axis('split').name = 'left'

        assert new_node1.shape == (3, 5, 2)
        assert new_node2.shape == (2, 5, 3)
        assert new_node1['right'].size() == 2

        assert unbound[0].shape == (3, 5, 3)
        assert unbound[1].shape == (3, 5, 3)
        assert unbound[0]['right'].size() == 3

        assert node1.shape == (3, 5, 3)
        assert node2.shape == (3, 5, 3)
        assert node1['right'].size() == 3

        assert node1['right'] == unbound[0]['right']
        assert node1['right'] != new_node1['right']
    
    def test_svdr_edge_rank_trace(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        network=net,
                        init_method='randn')
        node2 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node2',
                        network=net,
                        init_method='randn')
        
        node1['left'] ^ node2['left']
        edge = node1['right'] ^ node2['right']
        
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        new_node1, new_node2 = node1['right'].svdr(rank=2)
        
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert new_node1.shape == (3, 5, 2)
        assert new_node2.shape == (3, 5, 2)
        assert new_node1['right'].size() == 2

        assert len(net.nodes) == 6
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 4

    def test_svdr_edge_rank_trace_to_itself(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        network=net,
                        init_method='randn')

        edge = node1['right'] ^ node1['left']
        
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3
        
        with pytest.raises(ValueError):
            new_node1, new_node2 = node1['right'].svdr(rank=2)


class TestQR:  # MARK: TestQR

    @pytest.fixture
    def setup(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        network=net,
                        init_method='randn')
        node2 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node2',
                        network=net,
                        init_method='randn')

        edge = node1['right'] ^ node2['left']
        return net, edge, node1

    def test_qr_edge_inplace(self, setup):
        net, edge, node1 = setup
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        new_node1, new_node2 = node1['right'].qr_()

        assert tk.utils.erase_enum(new_node1.name) == \
               tk.utils.erase_enum(edge.node1.name)
        assert tk.utils.erase_enum(new_node2.name) == \
               tk.utils.erase_enum(edge.node2.name)
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert new_node1.shape == (3, 5, 15)
        assert new_node2.shape == (15, 5, 3)
        assert new_node1['right'].size() == 15

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

    def test_qr_batch_edge_inplace(self, setup):
        net, edge, node1 = setup

        edge.node1.get_axis('input').name = 'batch'
        edge.node2.get_axis('input').name = 'batch'

        assert edge.node1['batch'].is_batch()
        assert edge.node2['batch'].is_batch()

        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        new_node1, new_node2 = node1['right'].qr_()

        assert tk.utils.erase_enum(new_node1.name) == \
               tk.utils.erase_enum(edge.node1.name)
        assert tk.utils.erase_enum(new_node2.name) == \
               tk.utils.erase_enum(edge.node2.name)
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert new_node1.shape == (3, 5, 3)
        assert new_node2.shape == (3, 5, 3)
        assert new_node1['right'].size() == 3

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0
    
    def test_qr_edge_inplace_trace(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        network=net,
                        init_method='randn')
        node2 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node2',
                        network=net,
                        init_method='randn')
        
        node1['left'] ^ node2['left']
        edge = node1['right'] ^ node2['right']
        
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        new_node1, new_node2 = node1['right'].qr_()

        assert tk.utils.erase_enum(new_node1.name) == \
               tk.utils.erase_enum(edge.node1.name)
        assert tk.utils.erase_enum(new_node2.name) == \
               tk.utils.erase_enum(edge.node2.name)
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert new_node1.shape == (3, 5, 15)
        assert new_node2.shape == (3, 5, 15)
        assert new_node1['right'].size() == 15

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

    def test_qr_edge_inplace_trace_to_itself(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        network=net,
                        init_method='randn')

        edge = node1['right'] ^ node1['left']
        
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3
        
        with pytest.raises(ValueError):
            new_node1, new_node2 = node1['right'].qr_()

    def test_qr_edge(self, setup):
        net, edge, node1 = setup
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        new_node1, new_node2 = node1['right'].qr()
        
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert edge.node1.shape == (3, 5, 3)
        assert edge.node2.shape == (3, 5, 3)
        assert edge.size() == 3

        assert new_node1.shape == (3, 5, 15)
        assert new_node2.shape == (15, 5, 3)
        assert new_node1['right'].size() == 15

        assert len(net.nodes) == 5
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 3

        # Repeat operation
        new_node1, new_node2 = node1['right'].qr()

    def test_qr_batch_edge(self, setup):
        net, edge, node1 = setup

        edge.node1.get_axis('input').name = 'batch'
        edge.node2.get_axis('input').name = 'batch'

        assert edge.node1['batch'].is_batch()
        assert edge.node2['batch'].is_batch()

        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        new_node1, new_node2 = node1['right'].qr()
        
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert edge.node1.shape == (3, 5, 3)
        assert edge.node2.shape == (3, 5, 3)
        assert edge.size() == 3
        
        assert new_node1.shape == (3, 5, 3)
        assert new_node2.shape == (3, 5, 3)
        assert new_node1['right'].size() == 3

        assert len(net.nodes) == 7
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 5

        # Repeat operation
        new_node1, new_node2 = node1['right'].qr()

    def test_qr_result_from_operation(self, setup):
        net, edge, node1 = setup
        node2 = net['node2']

        stacked = tk.stack([node1, node2])
        unbound = tk.unbind(stacked)

        contracted = unbound[0] @ unbound[1]
        new_node1, new_node2 = contracted.split(node1_axes=['left', 'input_0'],
                                                node2_axes=[
                                                    'input_1', 'right'],
                                                mode='qr')
        new_node1.name = 'svd'
        new_node2.name = 'svd'
        new_node1.get_axis('split').name = 'right'
        new_node2.get_axis('split').name = 'left'

        assert new_node1.shape == (3, 5, 15)
        assert new_node2.shape == (15, 5, 3)
        assert new_node1['right'].size() == 15

        assert unbound[0].shape == (3, 5, 3)
        assert unbound[1].shape == (3, 5, 3)
        assert unbound[0]['right'].size() == 3

        assert node1.shape == (3, 5, 3)
        assert node2.shape == (3, 5, 3)
        assert node1['right'].size() == 3

        assert node1['right'] == unbound[0]['right']
        assert node1['right'] != new_node1['right']
    
    def test_qr_edge_trace(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        network=net,
                        init_method='randn')
        node2 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node2',
                        network=net,
                        init_method='randn')
        
        node1['left'] ^ node2['left']
        edge = node1['right'] ^ node2['right']
        
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        new_node1, new_node2 = node1['right'].qr()
        
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert new_node1.shape == (3, 5, 15)
        assert new_node2.shape == (3, 5, 15)
        assert new_node1['right'].size() == 15

        assert len(net.nodes) == 6
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 4

    def test_qr_edge_trace_to_itself(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        network=net,
                        init_method='randn')

        edge = node1['right'] ^ node1['left']
        
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3
        
        with pytest.raises(ValueError):
            new_node1, new_node2 = node1['right'].qr()


class TestRQ:  # MARK: TestRQ

    @pytest.fixture
    def setup(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        network=net,
                        init_method='randn')
        node2 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node2',
                        network=net,
                        init_method='randn')

        edge = node1['right'] ^ node2['left']
        return net, edge, node1

    def test_rq_edge_inplace(self, setup):
        net, edge, node1 = setup
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        new_node1, new_node2 = node1['right'].rq_()

        assert tk.utils.erase_enum(new_node1.name) == \
               tk.utils.erase_enum(edge.node1.name)
        assert tk.utils.erase_enum(new_node2.name) == \
               tk.utils.erase_enum(edge.node2.name)
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert new_node1.shape == (3, 5, 15)
        assert new_node2.shape == (15, 5, 3)
        assert new_node1['right'].size() == 15

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

    def test_rq_batch_edge_inplace(self, setup):
        net, edge, node1 = setup

        edge.node1.get_axis('input').name = 'batch'
        edge.node2.get_axis('input').name = 'batch'

        assert edge.node1['batch'].is_batch()
        assert edge.node2['batch'].is_batch()

        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        new_node1, new_node2 = node1['right'].rq_()

        assert tk.utils.erase_enum(new_node1.name) == \
               tk.utils.erase_enum(edge.node1.name)
        assert tk.utils.erase_enum(new_node2.name) == \
               tk.utils.erase_enum(edge.node2.name)
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert new_node1.shape == (3, 5, 3)
        assert new_node2.shape == (3, 5, 3)
        assert new_node1['right'].size() == 3

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0
    
    def test_rq_edge_inplace_trace(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        network=net,
                        init_method='randn')
        node2 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node2',
                        network=net,
                        init_method='randn')
        
        node1['left'] ^ node2['left']
        edge = node1['right'] ^ node2['right']
        
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        new_node1, new_node2 = node1['right'].rq_()

        assert tk.utils.erase_enum(new_node1.name) == \
               tk.utils.erase_enum(edge.node1.name)
        assert tk.utils.erase_enum(new_node2.name) == \
               tk.utils.erase_enum(edge.node2.name)
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert new_node1.shape == (3, 5, 15)
        assert new_node2.shape == (3, 5, 15)
        assert new_node1['right'].size() == 15

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

    def test_rq_edge_inplace_trace_to_itself(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        network=net,
                        init_method='randn')

        edge = node1['right'] ^ node1['left']
        
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3
        
        with pytest.raises(ValueError):
            new_node1, new_node2 = node1['right'].rq_()

    def test_rq_edge(self, setup):
        net, edge, node1 = setup
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        new_node1, new_node2 = node1['right'].rq()
        
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert edge.node1.shape == (3, 5, 3)
        assert edge.node2.shape == (3, 5, 3)
        assert edge.size() == 3

        assert new_node1.shape == (3, 5, 15)
        assert new_node2.shape == (15, 5, 3)
        assert new_node1['right'].size() == 15

        assert len(net.nodes) == 5
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 3

        # Repeat operation
        new_node1, new_node2 = node1['right'].rq()

    def test_rq_batch_edge(self, setup):
        net, edge, node1 = setup

        edge.node1.get_axis('input').name = 'batch'
        edge.node2.get_axis('input').name = 'batch'

        assert edge.node1['batch'].is_batch()
        assert edge.node2['batch'].is_batch()

        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        new_node1, new_node2 = node1['right'].rq()
        
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert edge.node1.shape == (3, 5, 3)
        assert edge.node2.shape == (3, 5, 3)
        assert edge.size() == 3
        
        assert new_node1.shape == (3, 5, 3)
        assert new_node2.shape == (3, 5, 3)
        assert new_node1['right'].size() == 3

        assert len(net.nodes) == 7
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 5

        # Repeat operation
        new_node1, new_node2 = node1['right'].rq()

    def test_rq_result_from_operation(self, setup):
        net, edge, node1 = setup
        node2 = net['node2']

        stacked = tk.stack([node1, node2])
        unbound = tk.unbind(stacked)

        contracted = unbound[0] @ unbound[1]
        new_node1, new_node2 = contracted.split(node1_axes=['left', 'input_0'],
                                                node2_axes=[
                                                    'input_1', 'right'],
                                                mode='rq')
        new_node1.name = 'svd'
        new_node2.name = 'svd'
        new_node1.get_axis('split').name = 'right'
        new_node2.get_axis('split').name = 'left'

        assert new_node1.shape == (3, 5, 15)
        assert new_node2.shape == (15, 5, 3)
        assert new_node1['right'].size() == 15

        assert unbound[0].shape == (3, 5, 3)
        assert unbound[1].shape == (3, 5, 3)
        assert unbound[0]['right'].size() == 3

        assert node1.shape == (3, 5, 3)
        assert node2.shape == (3, 5, 3)
        assert node1['right'].size() == 3

        assert node1['right'] == unbound[0]['right']
        assert node1['right'] != new_node1['right']
    
    def test_rq_edge_trace(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        network=net,
                        init_method='randn')
        node2 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node2',
                        network=net,
                        init_method='randn')
        
        node1['left'] ^ node2['left']
        edge = node1['right'] ^ node2['right']
        
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3

        new_node1, new_node2 = node1['right'].rq()
        
        assert new_node1.axes_names == edge.node1.axes_names
        assert new_node1.axes_names == edge.node1.axes_names

        assert new_node1.shape == (3, 5, 15)
        assert new_node2.shape == (3, 5, 15)
        assert new_node1['right'].size() == 15

        assert len(net.nodes) == 6
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 4

    def test_rq_edge_trace_to_itself(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(3, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        network=net,
                        init_method='randn')

        edge = node1['right'] ^ node1['left']
        
        assert isinstance(edge, tk.Edge)
        assert edge.size() == 3
        
        with pytest.raises(ValueError):
            new_node1, new_node2 = node1['right'].rq()


class TestContractEdge:  # MARK: TestContractEdge
    
    def test_contract_edge(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'input', 'right'),
                        name='node2',
                        init_method='randn',
                        network=net)
        edge = node1[2] ^ node2[0]

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        assert node1.successors == dict()
        assert node2.successors == dict()

        # Contract edge
        # To contract only one edge we have to call contract_between
        # with the particular list of shared edges we want to contract
        node3 = tk.contract(node1['right'])  # Same as node1['right'].contract()
        assert node3['left'] == node1['left']
        assert node3['input_0'] == node1['input']
        assert node3['right'] == node2['right']
        assert node3['input_1'] == node2['input']

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 1

        assert node1.successors != dict()
        assert node1.successors['contract_edges'][((node1['right'],), node1, node2)].child == node3
        assert node2.successors == dict()

    def test_contract_edge_with_contract_edges(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'input', 'right'),
                        name='node2',
                        init_method='randn',
                        network=net)
        edge = node1[2] ^ node2[0]

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        assert node1.successors == dict()
        assert node2.successors == dict()

        # Contract edge
        # To contract only one edge we have to call contract_between
        # with the particular list of shared edges we want to contract
        node3 = tk.contract_edges([node1['right']], node1, node2)
        assert node3['left'] == node1['left']
        assert node3['input_0'] == node1['input']
        assert node3['right'] == node2['right']
        assert node3['input_1'] == node2['input']

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 1

        assert node1.successors != dict()
        assert node1.successors['contract_edges'][((node1['right'],), node1, node2)].child == node3
        assert node2.successors == dict()

        # Cannot contract edges that are not shared (connected) between two nodes
        with pytest.raises(ValueError):
            tk.contract_edges([node1[0]], node1, node2)

    def test_trace_edge_with_contract_edges(self):
        node1 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        init_method='randn')
        edge = node1[2] ^ node1[0]

        assert len(node1.network.nodes) == 1
        assert len(node1.network.leaf_nodes) == 1
        assert len(node1.network.resultant_nodes) == 0

        assert node1.successors == dict()

        # Contract edge
        node2 = tk.contract_edges([node1[2]], node1, node1)
        assert len(node2.edges) == 1
        assert node2[0].axis1.name == 'input'

        assert len(node1.network.nodes) == 2
        assert len(node1.network.leaf_nodes) == 1
        assert len(node1.network.resultant_nodes) == 1

        assert node1.successors != dict()
        assert node1.successors['contract_edges'][((node1[2],), node1, node1)].child == node2

    def test_contract_edge_in_place(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'input', 'right'),
                        name='node2',
                        init_method='randn',
                        network=net)
        edge = node1[2] ^ node2[0]

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        assert node1.successors == dict()
        assert node2.successors == dict()

        # Contract edge
        node3 = edge.contract_()  # Same as node1.contract_between_(node2, [2])
        assert node3['left'] != node1['left']
        assert node3['input_0'] != node1['input']
        assert node3['right'] != node2['right']
        assert node3['input_1'] != node2['input']

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        assert node1.successors == dict()
        assert node2.successors == dict()

    def test_contract_edge_in_place_with_trace(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'input', 'right'),
                        name='node2',
                        init_method='randn',
                        network=net)
        node1[0] ^ node2[0]
        edge = node1[2] ^ node2[2]

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        assert node1.successors == dict()
        assert node2.successors == dict()

        # Contract edge
        node3 = edge.contract_()  # Same as node1.contract_between_(node2, [2])
        assert node3['left_0'] != node1['left']
        assert node3['input_0'] != node1['input']
        assert node3['left_1'] != node2['left']
        assert node3['input_1'] != node2['input']
        
        assert node3.is_connected_to(node3)

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        assert node1.successors == dict()
        assert node2.successors == dict()
    
    def test_contract_edge_in_place_trace_to_itself(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        edge = node1[0] ^ node1[2]

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        assert node1.successors == dict()

        # Contract edge
        node2 = edge.contract_()  # Same as node1.contract_between_(node1, [2])
        assert node2['input'] != node1['input']

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        assert node1.successors == dict()


class TestContractBetween:  # MARK: TestContractBetween

    def test_contract_nodes(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'input', 'right'),
                        name='node2',
                        init_method='randn',
                        network=net)
        node1['left'] ^ node2['left']
        node1['right'] ^ node2['right']

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        assert node1.successors == dict()
        assert node2.successors == dict()

        # Contract nodes
        node3 = node1 @ node2
        assert node3.shape == (5, 5)
        assert node3.axes_names == ['input_0', 'input_1']
        assert node3.edges == [node1['input'], node2['input']]
        assert node3.network == net

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 1

        assert node1.successors != dict()
        assert node1.successors['contract_edges'][(None, node1, node2)].child == node3
        assert node2.successors == dict()

        result_tensor = node3.tensor

        # Repeat contraction
        node4 = node1 @ node2
        assert node3 == node4
        assert torch.equal(result_tensor, node4.tensor)

    def test_contract_with_contract_between(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'input', 'right'),
                        name='node2',
                        init_method='randn',
                        network=net)
        node1['left'] ^ node2['left']
        node1['right'] ^ node2['right']

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        assert node1.successors == dict()
        assert node2.successors == dict()

        # Contract nodes
        node3 = node1.contract_between(node2)
        assert node3.shape == (5, 5)
        assert node3.axes_names == ['input_0', 'input_1']
        assert node3.edges == [node1['input'], node2['input']]
        assert node3.network == net

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 1

        assert node1.successors != dict()
        assert node1.successors['contract_edges'][(None, node1, node2)].child == node3
        assert node2.successors == dict()

        result_tensor = node3.tensor

        # Repeat contraction
        node4 = node1.contract_between(node2)
        assert node3 == node4
        assert torch.equal(result_tensor, node4.tensor)

    def test_contract_paramnodes(self):
        net = tk.TensorNetwork()
        node1 = tk.ParamNode(shape=(2, 5, 2),
                             axes_names=('left', 'input', 'right'),
                             name='node1',
                             init_method='randn',
                             network=net)
        node2 = tk.ParamNode(shape=(2, 5, 2),
                             axes_names=('left', 'input', 'right'),
                             name='node1',
                             init_method='randn',
                             network=net)
        node1['left'] ^ node2['left']
        node1['right'] ^ node2['right']

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        assert node1.successors == dict()
        assert node2.successors == dict()

        # Contract nodes
        node3 = node1 @ node2
        assert node3.shape == (5, 5)
        assert node3.axes_names == ['input_0', 'input_1']
        assert node3.edges == [node1['input'], node2['input']]
        assert node3.network == net

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 1

        assert node1.successors != dict()
        assert node1.successors['contract_edges'][(None, node1, node2)].child == node3
        assert node2.successors == dict()

        result_tensor = node3.tensor

        # Repeat contraction
        node4 = node1 @ node2
        assert node3 == node4
        assert torch.equal(result_tensor, node4.tensor)

        # Compute gradient
        node3.sum().backward()
        assert not torch.equal(node1.grad, torch.zeros(node1.shape))
        assert not torch.equal(node2.grad, torch.zeros(node2.shape))

        net.zero_grad(set_to_none=False)
        assert torch.equal(node1.grad, torch.zeros(node1.shape))
        assert torch.equal(node2.grad, torch.zeros(node2.shape))
    
    def test_contract_node_paramnode(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node2 = tk.ParamNode(shape=(2, 5, 2),
                             axes_names=('left', 'input', 'right'),
                             name='node1',
                             init_method='randn',
                             network=net)
        node1['left'] ^ node2['left']
        node1['right'] ^ node2['right']

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        assert node1.successors == dict()
        assert node2.successors == dict()

        # Contract nodes
        node3 = node1 @ node2
        assert node3.shape == (5, 5)
        assert node3.axes_names == ['input_0', 'input_1']
        assert node3.edges == [node1['input'], node2['input']]
        assert node3.network == net

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 1

        assert node1.successors != dict()
        assert node1.successors['contract_edges'][(None, node1, node2)].child == node3
        assert node2.successors == dict()

        result_tensor = node3.tensor

        # Repeat contraction
        node4 = node1 @ node2
        assert node3 == node4
        assert torch.equal(result_tensor, node4.tensor)

        # Compute gradient
        node3.sum().backward()
        assert not torch.equal(node2.grad, torch.zeros(node2.shape))

        net.zero_grad(set_to_none=False)
        assert torch.equal(node2.grad, torch.zeros(node2.shape))

    def test_trace_node(self):
        node1 = tk.Node(shape=(2, 5, 5, 2),
                        axes_names=('left', 'input', 'input', 'right'),
                        name='node1',
                        init_method='randn')
        node1['left'] ^ node1['right']
        node1['input_0'] ^ node1['input_1']

        assert len(node1.network.nodes) == 1
        assert len(node1.network.leaf_nodes) == 1
        assert len(node1.network.resultant_nodes) == 0

        assert node1.successors == dict()

        # Contract edge
        node2 = node1 @ node1
        assert node2.shape == ()
        assert len(node2.edges) == 0

        assert len(node1.network.nodes) == 2
        assert len(node1.network.leaf_nodes) == 1
        assert len(node1.network.resultant_nodes) == 1

        assert node1.successors != dict()
        assert node1.successors['contract_edges'][(None, node1, node1)].child == node2

        result_tensor = node2.tensor

        # Repeat traces
        node3 = node1 @ node1
        assert node2 == node3
        assert torch.equal(result_tensor, node3.tensor)

    def test_trace_paramnode(self):
        node1 = tk.ParamNode(shape=(2, 5, 5, 2),
                             axes_names=('left', 'input', 'input', 'right'),
                             name='node1',
                             init_method='randn')
        node1['left'] ^ node1['right']
        node1['input_0'] ^ node1['input_1']

        assert len(node1.network.nodes) == 1
        assert len(node1.network.leaf_nodes) == 1
        assert len(node1.network.resultant_nodes) == 0

        assert node1.successors == dict()

        # Contract edge
        node2 = node1 @ node1
        assert node2.shape == ()
        assert len(node2.edges) == 0

        assert len(node1.network.nodes) == 2
        assert len(node1.network.leaf_nodes) == 1
        assert len(node1.network.resultant_nodes) == 1

        assert node1.successors != dict()
        assert node1.successors['contract_edges'][(None, node1, node1)].child == node2

        result_tensor = node2.tensor

        # Repeat traces
        node3 = node1 @ node1
        assert node2 == node3
        assert torch.equal(result_tensor, node3.tensor)

        # Compute gradient
        node2.sum().backward()
        assert not torch.equal(node1.grad, torch.zeros(node1.shape))

        node1.network.zero_grad(set_to_none=False)
        assert torch.equal(node1.grad, torch.zeros(node1.shape))

    def test_trace_with_batch(self):
        node1 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'batch', 'right'),
                        name='node1',
                        init_method='randn')
        node1['left'] ^ node1['right']

        assert len(node1.network.nodes) == 1
        assert len(node1.network.leaf_nodes) == 1
        assert len(node1.network.resultant_nodes) == 0

        assert node1.successors == dict()

        # Contract edge
        node2 = node1 @ node1
        assert node2.shape == (5,)
        assert len(node2.edges) == 1

        assert len(node1.network.nodes) == 2
        assert len(node1.network.leaf_nodes) == 1
        assert len(node1.network.resultant_nodes) == 1

        assert node1.successors != dict()
        assert node1.successors['contract_edges'][(None, node1, node1)].child == node2

        result_tensor = node2.tensor

        # Repeat traces
        node3 = node1 @ node1
        assert node2 == node3
        assert torch.equal(result_tensor, node3.tensor)

        # Repeat contraction changing batch size
        node1.tensor = torch.randn(2, 7, 2)

        node4 = node1 @ node1
        assert node2 == node4
        assert not torch.equal(result_tensor, node4.tensor)

    def test_contract_with_same_batch(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'batch', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'batch', 'right'),
                        name='node2',
                        init_method='randn',
                        network=net)
        node1['left'] ^ node2['left']
        node1['right'] ^ node2['right']

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        assert node1.successors == dict()
        assert node2.successors == dict()

        # Contract nodes
        node3 = node1 @ node2
        assert node3.shape == (5,)
        assert node3.axes_names == ['batch']
        assert node3.edges == [node1['batch']]
        assert node3.network == net

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 1

        assert node1.successors != dict()
        assert node1.successors['contract_edges'][(None, node1, node2)].child == node3
        assert node2.successors == dict()

        result_tensor = node3.tensor

        # Repeat contraction
        node4 = node1 @ node2
        assert node3 == node4
        assert torch.equal(result_tensor, node4.tensor)
        
        # Repeat contraction changing batch size
        node1.tensor = torch.randn(2, 10, 2)
        node2.tensor = torch.randn(2, 10, 2)
        node5 = node1 @ node2
        assert node3 == node5
        assert not torch.equal(result_tensor, node5.tensor)
        assert node5.shape == (10,)

    def test_contract_with_diff_batch(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'batch1', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'batch2', 'right'),
                        name='node2',
                        init_method='randn',
                        network=net)
        node1['left'] ^ node2['left']
        node1['right'] ^ node2['right']

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        assert node1.successors == dict()
        assert node2.successors == dict()

        # Contract nodes
        node3 = node1 @ node2
        assert node3.shape == (5, 5)
        assert node3.axes_names == ['batch1', 'batch2']
        assert node3.edges == [node1['batch1'], node2['batch2']]
        assert node3.network == net

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 1

        assert node1.successors != dict()
        assert node1.successors['contract_edges'][(None, node1, node2)].child == node3
        assert node2.successors == dict()

        result_tensor = node3.tensor

        # Repeat contraction
        node4 = node1 @ node2
        assert node3 == node4
        assert torch.equal(result_tensor, node4.tensor)

        # Repeat contraction changing batch sizes
        node1.tensor = torch.randn(2, 7, 2)
        node2.tensor = torch.randn(2, 11, 2)

        node5 = node1 @ node2
        assert node3 == node5
        assert not torch.equal(result_tensor, node5.tensor)
        assert node3.shape == (7, 11)

    def test_contract_several_batches(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(2, 10, 15, 5),
                        axes_names=('input', 'batch',
                                    'my_batch', 'other_batch'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(2, 10, 20, 5),
                        axes_names=('input', 'batch',
                                    'your_batch', 'other_batch'),
                        name='node2',
                        init_method='randn',
                        network=net)
        node1['input'] ^ node2['input']

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        assert node1.successors == dict()
        assert node2.successors == dict()

        # Contract nodes
        node3 = node1 @ node2
        assert node3.shape == (10, 5, 15, 20)
        assert node3.axes_names == ['batch', 'other_batch',
                                    'my_batch', 'your_batch']
        assert node3.edges == [node1['batch'], node1['other_batch'],
                               node1['my_batch'], node2['your_batch']]
        assert node3.network == net

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 1

        assert node1.successors != dict()
        assert node1.successors['contract_edges'][(None, node1, node2)].child == node3
        assert node2.successors == dict()

        result_tensor = node3.tensor

        # Repeat contraction
        node4 = node1 @ node2
        assert node3 == node4
        assert torch.equal(result_tensor, node4.tensor)

        # Repeat contraction changing batch sizes
        node1.tensor = torch.randn(2, 12, 17, 7)
        node2.tensor = torch.randn(2, 12, 23, 7)

        node5 = node1 @ node2
        assert node3 == node5
        assert not torch.equal(result_tensor, node5.tensor)

    def test_contract_nodes_in_place(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'input', 'right'),
                        name='node2',
                        init_method='randn',
                        network=net)
        node3 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'input', 'right'),
                        name='node3',
                        init_method='randn',
                        network=net)
        node1['right'] ^ node2['left']
        node2['right'] ^ node3['left']

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 3
        assert len(net.resultant_nodes) == 0

        assert node1.successors == dict()
        assert node2.successors == dict()

        # Contract nodes in_place
        node4 = node1.contract_between_(node2)
        assert isinstance(node4, tk.Node)
        assert node4.shape == (2, 5, 5, 2)
        assert node4.axes_names == ['left', 'input_0', 'input_1', 'right']

        assert node4['left'] != node1['left']
        assert node4['input_0'] != node1['input']
        assert node4['input_1'] != node2['input']
        assert node4['right'] != node2['right']

        assert node4['right'] == node3['left']

        assert node4.network == net
        assert node1.network != net
        assert node2.network != net

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        assert node1.successors == dict()
        assert node2.successors == dict()

        # Repeat contraction -> Now node1 and node2 are
        # disconnected and are not in the same network
        with pytest.raises(ValueError):
            node4 = node1.contract_between_(node2)
    
    def test_contract_node_in_place_trace_to_itself(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'input', 'right'),
                        name='node1',
                        init_method='randn',
                        network=net)
        node1['right'] ^ node1['left']

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        assert node1.successors == dict()

        # Contract nodes in_place
        node2 = node1.contract_between_(node1)
        assert isinstance(node2, tk.Node)
        assert node2.shape == (5,)
        assert node2.axes_names == ['input']
        assert node2['input'] != node1['input']
        
        assert node1.network != net
        assert node2.network == net

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        assert node1.successors == dict()

        # Repeat contraction -> Now node1 and node1 are
        # disconnected and are not in the same network
        with pytest.raises(ValueError):
            node2 = node1.contract_between_(node1)

    def test_contract_paramnodes_in_place(self):
        net = tk.TensorNetwork()
        node1 = tk.ParamNode(shape=(2, 5, 2),
                             axes_names=('left', 'input', 'right'),
                             name='node1',
                             init_method='randn',
                             network=net)
        node2 = tk.ParamNode(shape=(2, 5, 2),
                             axes_names=('left', 'input', 'right'),
                             name='node2',
                             init_method='randn',
                             network=net)
        node3 = tk.ParamNode(shape=(2, 5, 2),
                             axes_names=('left', 'input', 'right'),
                             name='node3',
                             init_method='randn',
                             network=net)
        node1['right'] ^ node2['left']
        node2['right'] ^ node3['left']

        assert len(net.nodes) == 3
        assert len(net.leaf_nodes) == 3
        assert len(net.resultant_nodes) == 0

        assert node1.successors == dict()
        assert node2.successors == dict()

        # Contract nodes in_place
        node4 = node1.contract_between_(node2)

        # Careful! even in in_place mode, it returns a Node,
        # not a ParamNode
        assert isinstance(node4, tk.Node)

        # We can parameterize the node later
        node4 = node4.parameterize()
        assert isinstance(node4, tk.ParamNode)

        assert node4.shape == (2, 5, 5, 2)
        assert node4.axes_names == ['left', 'input_0', 'input_1', 'right']

        assert node4['left'] != node1['left']
        assert node4['input_0'] != node1['input']
        assert node4['input_1'] != node2['input']
        assert node4['right'] != node2['right']

        assert node4['right'] == node3['left']

        assert net.edges == node3.edges[1:] + node4.edges[:-1]

        assert node4.network == net
        assert node1.network != net
        assert node2.network != net

        assert len(net.nodes) == 2
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0

        assert node1.successors == dict()
        assert node2.successors == dict()

        # Repeat contraction -> Now node1 and node2 are
        # disconnected and are not in the same network
        with pytest.raises(ValueError):
            node4 = node1.contract_between_(node2)
    
    def test_contract_paramnode_in_place_trace_to_itself(self):
        net = tk.TensorNetwork()
        node1 = tk.ParamNode(shape=(2, 5, 2),
                             axes_names=('left', 'input', 'right'),
                             name='node1',
                             init_method='randn',
                             network=net)
        node1['right'] ^ node1['left']

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        assert node1.successors == dict()

        # Contract nodes in_place
        node2 = node1.contract_between_(node1)
        assert isinstance(node2, tk.Node)
        assert node2.shape == (5,)
        assert node2.axes_names == ['input']
        assert node2['input'] != node1['input']
        
        assert node1.network != net
        assert node2.network == net

        assert len(net.nodes) == 1
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        assert node1.successors == dict()

        # Repeat contraction -> Now node1 and node1 are
        # disconnected and are not in the same network
        with pytest.raises(ValueError):
            node2 = node1.contract_between_(node1)


@tk.operation
def contract_rescale_reference_test_op(node1, node2):
    """
    The downstream operation of issue #1, which ``contract_between`` with
    ``keep`` and ``rescale`` replaces: a dangling axis of the same name in
    both nodes is kept once, and the result is divided by its largest |entry|
    per sample, whose log is returned.
    """
    edges2 = {id(e) for e in node2.edges}
    names2 = {ax.name for ax in node2.axes}
    letters = iter("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
    sub1, sub2, out_axes, out_sub = [], [], [], []
    letter_of_edge, merged = {}, set()
    for ax in node1.axes:
        edge = node1.get_edge(ax)
        letter = next(letters)
        sub1.append(letter)
        if not edge.is_dangling() and id(edge) in edges2:
            letter_of_edge[id(edge)] = letter
            continue
        if edge.is_dangling() and ax.name in names2 and \
                node2.get_edge(ax.name).is_dangling():
            merged.add(ax.name)
            letter_of_edge[ax.name] = letter
        out_axes.append(ax)
        out_sub.append(letter)
    for ax in node2.axes:
        edge = node2.get_edge(ax)
        if id(edge) in letter_of_edge:
            sub2.append(letter_of_edge[id(edge)])
        elif ax.name in merged:
            sub2.append(letter_of_edge[ax.name])
        else:
            letter = next(letters)
            sub2.append(letter)
            out_axes.append(ax)
            out_sub.append(letter)
    equation = f"{''.join(sub1)},{''.join(sub2)}->{''.join(out_sub)}"
    batch = [i for i, ax in enumerate(out_axes) if ax.is_batch()]
    other = tuple(i for i in range(len(out_axes)) if i not in batch)

    def kernel(tensor1, tensor2):
        result = torch.einsum(equation, tensor1, tensor2)
        magnitude = result.detach()
        scale = magnitude.abs().amax(dim=other, keepdim=True) if other \
            else magnitude.abs()
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        log_scale = scale.log().reshape(result.shape[batch[0]] if batch else ())
        return result / scale, log_scale

    return kernel, (out_axes, ["batch"] if batch else [])


class TestContractKeepRescale:  # MARK: TestContractKeepRescale
    
    # Rescaled values have max |entry| 1: the atol is relative to the scale
    RTOL = 1e-12
    ATOL = 1e-12
    
    @staticmethod
    def _case(case, dtype):
        """Leaves, connected pairs, kept axes and order of contraction."""
        def rand(*shape, std=1.):
            return std * torch.randn(*shape, dtype=dtype)
        
        if case == 'batch_only':
            leaves = [('p', rand(5, 3), ('batch', 'a')),
                      ('q', rand(5, 4), ('batch', 'b'))]
            return leaves, [], (), [('p', 'q')]
        if case == 'kept_summed':
            leaves = [('p', rand(5, 3, 4, 2), ('batch', 'x', 's', 'u')),
                      ('q', rand(5, 4, 3, 6), ('batch', 't', 'x', 'v'))]
            return leaves, [(('p', 's'), ('q', 't'))], ('x',), [('p', 'q')]
        # chain: bond 6, std 4, ~1e40 after 40 steps
        leaves = [(f'm{i}', rand(3, 6, 6, std=4.), ('batch', 'left', 'right'))
                  for i in range(40)]
        pairs = [((f'm{i}', 'right'), (f'm{i + 1}', 'left')) for i in range(39)]
        order = [('m0', 'm1')] + [(None, f'm{i}') for i in range(2, 40)]
        return leaves, pairs, (), order
    
    @staticmethod
    def _run(leaves, pairs, kept, order, reference):
        net = tk.TensorNetwork()
        nodes = {name: tk.ParamNode(tensor=tensor, axes_names=axes,
                                    name=name, network=net)
                 for name, tensor, axes in leaves}
        for (n1, a1), (n2, a2) in pairs:
            nodes[n1][a1] ^ nodes[n2][a2]
        
        result, log_scale = None, None
        for first, second in order:
            node1 = result if first is None else nodes[first]
            if reference:
                result, log_n = contract_rescale_reference_test_op(
                    node1, nodes[second])
            else:
                result, log_n = tk.contract_between(node1, nodes[second],
                                                    keep=kept, rescale=True)
            log_scale = log_n if log_scale is None else log_scale + log_n
        return nodes, result, log_scale
    
    @pytest.mark.parametrize('case', ['batch_only', 'kept_summed', 'chain'])
    @pytest.mark.parametrize('dtype', [torch.float64, torch.complex128])
    def test_matches_downstream_operation(self, case, dtype):
        torch.manual_seed(0)
        spec = self._case(case, dtype)
        ref_nodes, ref, ref_log = self._run(*spec, reference=True)
        nodes, result, log_scale = self._run(*spec, reference=False)
        
        names = ref.axes_names
        assert sorted(result.axes_names) == sorted(names)
        tensor = result.tensor.permute(
            [result.axes_names.index(name) for name in names])
        assert torch.allclose(tensor, ref.tensor,
                              rtol=self.RTOL, atol=self.ATOL)
        assert log_scale.axes_names == ref_log.axes_names
        assert torch.allclose(log_scale.tensor, ref_log.tensor,
                              rtol=self.RTOL, atol=self.ATOL)
        
        for res, log in [(ref, ref_log), (result, log_scale)]:
            (res.tensor.abs().sum() + log.tensor.sum()).backward()
        for name in nodes:
            grad, ref_grad = nodes[name].grad, ref_nodes[name].grad
            assert torch.allclose(grad, ref_grad, rtol=self.RTOL,
                                  atol=self.ATOL * ref_grad.abs().max())
    
    @pytest.mark.parametrize('dtype', [torch.float64, torch.complex128])
    def test_chain_log_value_and_overflow(self, dtype):
        torch.manual_seed(0)
        leaves, pairs, kept, order = self._case('chain', dtype)
        _, result, log_scale = self._run(leaves, pairs, kept, order, False)
        
        dense = leaves[0][1]
        for _, tensor, _ in leaves[1:]:
            dense = dense @ tensor
        log_value = result.tensor.detach().abs().log() + \
            log_scale.tensor.detach()[:, None, None]
        assert torch.allclose(log_value, dense.abs().log(), rtol=1e-10)
        
        # Without rescaling, the chain overflows in single precision
        single = torch.complex64 if dtype.is_complex else torch.float32
        unscaled = leaves[0][1].to(single)
        for _, tensor, _ in leaves[1:]:
            unscaled = unscaled @ tensor.to(single)
        assert not unscaled.isfinite().all()
    
    def test_trace_and_replay(self):
        torch.manual_seed(0)
        leaves, pairs, kept, order = self._case('chain', torch.float64)
        
        class ChainTN(tk.TensorNetwork):
            
            def __init__(self):
                super().__init__(name='chain')
                self.leaves = {name: tk.ParamNode(tensor=tensor,
                                                  axes_names=axes,
                                                  name=name,
                                                  network=self)
                               for name, tensor, axes in leaves}
                for (n1, a1), (n2, a2) in pairs:
                    self.leaves[n1][a1] ^ self.leaves[n2][a2]
            
            def contract(self):
                result, log_scale = None, None
                for first, second in order:
                    node1 = result if first is None else self.leaves[first]
                    result, log_n = node1.contract_between(self.leaves[second],
                                                           rescale=True)
                    log_scale = log_n if log_scale is None else log_scale + log_n
                return result, log_scale
        
        net = ChainTN()
        expected = [tensor.detach() for tensor in net()]
        net.trace()
        resultant = dict(net.resultant_nodes)
        n_ops = len(net._seq_ops)
        for _ in range(2):
            for tensor, exp in zip(net(), expected):
                assert torch.allclose(tensor, exp, rtol=self.RTOL,
                                      atol=self.ATOL)
            # The second call reuses the resultant nodes
            assert net.resultant_nodes == resultant
            assert len(net._seq_ops) == n_ops
    
    def test_keep(self):
        net = tk.TensorNetwork()
        ket = tk.randn(shape=(5, 3, 4), axes_names=('batch', 'x', 'right'),
                       network=net)
        bra = tk.randn(shape=(5, 4, 3), axes_names=('batch', 'left', 'x'),
                       network=net)
        ket['right'] ^ bra['left']
        
        result = tk.contract_between(ket, bra, keep='x')
        assert result.axes_names == ['batch', 'x']
        assert result['x'] is ket['x']
        assert torch.allclose(result.tensor,
                              torch.einsum('bxr,brx->bx',
                                           ket.tensor, bra.tensor))
        
        # Same as a list, and cached with its own key
        assert ket.contract_between(bra, keep=['x']) is result
        assert ket.successors['contract_edges'][
            (None, ket, bra, ('x',), False)].child is result
        
        # Without keep, as before: both legs are kept, as an outer product
        result2 = ket @ bra
        assert result2.axes_names == ['batch', 'x_0', 'x_1']
        assert ket.successors['contract_edges'][(None, ket, bra)].child \
            is result2
    
    def test_shared_batch_or_kept_only(self):
        net = tk.TensorNetwork()
        node1 = tk.randn(shape=(5, 3), axes_names=('batch', 'a'), network=net)
        node2 = tk.randn(shape=(5, 4), axes_names=('batch', 'b'), network=net)
        result = node1 @ node2
        assert result.axes_names == ['batch', 'a', 'b']
        assert torch.allclose(result.tensor,
                              torch.einsum('ba,bc->bac',
                                           node1.tensor, node2.tensor))
        
        node3 = tk.randn(shape=(3, 2), axes_names=('a', 'c'), network=net)
        result = tk.contract_between(node1, node3, keep='a')
        assert result.axes_names == ['a', 'batch', 'c']
        assert torch.allclose(result.tensor,
                              torch.einsum('ba,ac->abc',
                                           node1.tensor, node3.tensor))
        
        # Nothing shared: an error, unless the contraction rescales
        node4 = tk.randn(shape=(2,), axes_names=('c',), network=net)
        with pytest.raises(ValueError, match='No batch edges, kept edges'):
            node1 @ node4
    
    @pytest.mark.parametrize('batch', [False, True])
    def test_rescale_nothing_shared(self, batch):
        # A step of a contraction path may pair nodes that share nothing
        net = tk.TensorNetwork()
        node1 = tk.randn(shape=(2, 3), axes_names=('a', 'b'), network=net,
                         dtype=torch.float64)
        shape, names = ((5, 4), ('batch', 'c')) if batch else ((4,), ('c',))
        node2 = tk.randn(shape=shape, axes_names=names, network=net,
                         dtype=torch.float64)
        for _ in range(2):  # recorded, then replayed
            result, log_scale = tk.contract_between(node1, node2,
                                                    rescale=True)
            assert result.axes_names == ['a', 'b'] + list(names)
            value = result.tensor * log_scale.tensor.exp().reshape(
                (1, 1, 5, 1) if batch else ())
            expected = torch.einsum('ab,...c->ab...c', node1.tensor,
                                    node2.tensor)
            assert torch.allclose(value, expected)
    
    def test_rescale(self):
        net = tk.TensorNetwork()
        node1 = tk.randn(shape=(5, 3), axes_names=('batch', 'a'), network=net)
        node2 = tk.randn(shape=(3,), axes_names=('a',), network=net)
        node1['a'] ^ node2['a']
        
        result, log_scale = tk.contract_between(node1, node2, rescale=True)
        assert log_scale.axes_names == ['batch']
        assert log_scale['batch'] is node1['batch']
        assert torch.allclose(result.tensor.abs(), torch.ones(5))
        assert torch.allclose(result.tensor * log_scale.tensor.exp(),
                              node1.tensor @ node2.tensor)
        
        # A zero result keeps scale 1. Without batch, the log-scale node has
        # no axes
        node3 = tk.zeros(shape=(3,), axes_names=('a',), network=net)
        node4 = tk.randn(shape=(3,), axes_names=('a',), network=net)
        node3['a'] ^ node4['a']
        result, log_scale = node3.contract_between(node4, rescale=True)
        assert log_scale.shape == ()
        assert result.tensor == 0. and log_scale.tensor == 0.
    
    def test_rescale_stack(self):
        net = tk.TensorNetwork()
        nodes1 = [tk.randn(shape=(5, 2, 3),
                           axes_names=('batch', 'left', 'right'),
                           network=net)
                  for _ in range(4)]
        nodes2 = [tk.randn(shape=(5, 3, 2),
                           axes_names=('batch', 'left', 'right'),
                           network=net)
                  for _ in range(4)]
        for node1, node2 in zip(nodes1, nodes2):
            node1['right'] ^ node2['left']
        stack1, stack2 = tk.stack(nodes1), tk.stack(nodes2)
        stack1['right'] ^ stack2['left']
        
        result, log_scale = stack1.contract_between(stack2, rescale=True)
        assert isinstance(log_scale, tk.StackNode)
        assert log_scale.axes_names == ['stack', 'batch']
        for unbound, log, node1, node2 in zip(tk.unbind(result),
                                              tk.unbind(log_scale),
                                              nodes1, nodes2):
            assert torch.allclose(unbound.tensor * log.tensor.exp()[:, None, None],
                                  node1.tensor @ node2.tensor)
    
    def test_errors(self):
        net = tk.TensorNetwork()
        node1 = tk.randn(shape=(5, 3, 4), axes_names=('batch', 'x', 'y'),
                         network=net)
        node2 = tk.randn(shape=(5, 2, 4), axes_names=('batch', 'x', 'y'),
                         network=net)
        node3 = tk.randn(shape=(4,), axes_names=('z',), network=net)
        node1['y'] ^ node3['z']
        
        # Kept axes should be dangling axes of both nodes, of the same size
        with pytest.raises(ValueError, match='same size'):
            tk.contract_between(node1, node2, keep='x')
        with pytest.raises(ValueError, match='dangling axis of both nodes'):
            tk.contract_between(node1, node2, keep='w')
        with pytest.raises(ValueError, match='dangling axis of both nodes'):
            tk.contract_between(node1, node2, keep='y')
        
        # Not in a trace
        node4 = tk.randn(shape=(5, 2, 2), axes_names=('batch', 'i', 'j'),
                         network=net)
        node4['i'] ^ node4['j']
        with pytest.raises(ValueError, match='with itself'):
            tk.contract_edges([node4['i']], node4, node4, keep='batch')
        
        with pytest.raises(TypeError, match='`keep`'):
            tk.contract_between(node1, node3, keep=3)
        with pytest.raises(TypeError, match='`keep`'):
            tk.contract_between(node1, node3, keep=[3])
        with pytest.raises(TypeError, match='`rescale`'):
            tk.contract_between(node1, node3, rescale=1)


class TestContractSumOut:  # MARK: TestContractSumOut
    
    # Five nodes share the axis "c": pairs of positions in the list of nodes,
    # where each result is appended. The last pair is the only one left with "c"
    ORDERS = {'chain': [(0, 1), (5, 2), (6, 3), (7, 4)],
              'chain_reversed': [(4, 3), (2, 5), (1, 6), (7, 0)],
              'tree': [(0, 1), (2, 3), (6, 4), (5, 7)]}
    EQUATION = ','.join(f'z{i}c' for i in 'abdef') + '->zabdef'
    
    @staticmethod
    def _contract(nodes, order, rescale):
        """The last step sums "c", the others keep it."""
        nodes, log_scales = list(nodes), []
        for i, j in order:
            option = 'sum_out' if (i, j) == order[-1] else 'keep'
            result = nodes[i].contract_between(nodes[j], rescale=rescale,
                                               **{option: 'c'})
            if rescale:
                result, log_scale = result
                log_scales.append(log_scale)
            nodes.append(result)
        return nodes[-1], log_scales
    
    @classmethod
    def _value(cls, names, tensor, log_scales):
        """Tensor with axes (batch, x0, ..., x4) and its scale."""
        tensor = tensor.permute([names.index(name) for name in
                                 ['batch'] + [f'x{i}' for i in range(5)]])
        if log_scales:
            scale = sum(log_scales).exp()
            tensor = tensor * scale.reshape(-1, 1, 1, 1, 1, 1)
        return tensor
    
    @pytest.mark.parametrize('order', ORDERS)
    @pytest.mark.parametrize('rescale', [False, True])
    @pytest.mark.parametrize('dtype', [torch.float64, torch.complex128])
    def test_hyperedge(self, order, rescale, dtype):
        torch.manual_seed(0)
        net = tk.TensorNetwork()
        nodes = [tk.randn(shape=(7, i + 2, 4), axes_names=('batch', f'x{i}', 'c'),
                          name=f'node{i}', network=net, param_node=True,
                          dtype=dtype)
                 for i in range(5)]
        tensors = [node.tensor for node in nodes]
        expected = torch.einsum(self.EQUATION, *tensors)
        weight = torch.randn_like(expected)
        expected_grads = torch.autograd.grad(
            (expected * weight).sum().abs(), tensors)
        
        for _ in range(2):  # first call, then from the successors
            result, log_scales = self._contract(nodes, self.ORDERS[order],
                                                rescale)
            assert sorted(result.axes_names) == \
                ['batch'] + [f'x{i}' for i in range(5)]
            value = self._value(result.axes_names, result.tensor,
                                [log.tensor for log in log_scales])
            assert torch.allclose(value, expected, rtol=1e-10, atol=1e-10)
            if not rescale:  # log-scales are detached
                grads = torch.autograd.grad(
                    (value * weight).sum().abs(), tensors)
                for grad, expected_grad in zip(grads, expected_grads):
                    assert torch.allclose(grad, expected_grad,
                                          rtol=1e-10, atol=1e-10)
    
    @pytest.mark.parametrize('order', ORDERS)
    @pytest.mark.parametrize('dtype', [torch.float64, torch.complex128])
    def test_hyperedge_rescaled_grads(self, order, dtype):
        """The gradient of log|value|, which log|result| + log_scale has."""
        torch.manual_seed(0)
        net = tk.TensorNetwork()
        nodes = [tk.randn(shape=(7, 4), axes_names=('batch', 'c'),
                          name=f'node{i}', network=net, param_node=True,
                          dtype=dtype)
                 for i in range(5)]
        tensors = [node.tensor for node in nodes]
        expected = torch.einsum('zc,zc,zc,zc,zc->z', *tensors).abs().log()
        expected_grads = torch.autograd.grad(expected.sum(), tensors)
        for _ in range(2):
            result, log_scales = self._contract(nodes, self.ORDERS[order],
                                                rescale=True)
            assert result.axes_names == ['batch']
            value = result.tensor.abs().log() + \
                sum(log.tensor for log in log_scales)
            assert torch.allclose(value, expected, rtol=1e-10, atol=1e-10)
            grads = torch.autograd.grad(value.sum(), tensors)
            for grad, expected_grad in zip(grads, expected_grads):
                assert torch.allclose(grad, expected_grad,
                                      rtol=1e-10, atol=1e-10)
    
    @pytest.mark.parametrize('order', ORDERS)
    @pytest.mark.parametrize('rescale', [False, True])
    @pytest.mark.parametrize('free', [False, True])
    def test_recorded_on_size_1(self, order, rescale, free):
        torch.manual_seed(0)
        contract = self._contract
        
        class CPNet(tk.TensorNetwork):
            
            def contract(self):
                inputs = [self.input_node((1, 1, 1), ('batch', f'x{i}', 'c'),
                                          dtype=torch.float64)
                          for i in range(5)]
                result, log_scales = contract(inputs, order_, rescale)
                self.names = result.axes_names
                return (result, *log_scales)
        
        order_ = self.ORDERS[order]
        net = CPNet()
        net.free_intermediates = free
        n_resultant = None
        # Batch size, size of "c"; the record is on inputs of size 1
        for batch, size in [(1, 1), (6, 4), (3, 7), (1, 5), (8, 1)]:
            data = [torch.randn(batch, 2 + (i + size) % 3, size,
                                dtype=torch.float64, requires_grad=True)
                    for i in range(5)]
            tensor, *log_scales = net(data)
            value = self._value(net.names, tensor, log_scales)
            expected = torch.einsum(self.EQUATION, *data)
            assert value.shape == expected.shape
            assert torch.allclose(value, expected, rtol=1e-10, atol=1e-10)
            
            # Recorded once: later calls create no nodes
            if n_resultant is None:
                n_resultant = len(net.resultant_nodes)
            assert len(net.resultant_nodes) == n_resultant
            assert len(net._programs) == 1
    
    @pytest.mark.parametrize('rescale', [False, True])
    def test_with_connected_edges_and_keep(self, rescale):
        torch.manual_seed(0)
        net = tk.TensorNetwork()
        # Sizes differ, and axes come in another order in each node
        node1 = tk.randn(shape=(2, 3, 4, 5, 6, 7),
                         axes_names=('c', 'a', 'x', 'right', 'batch', 'd'),
                         network=net, dtype=torch.float64)
        node2 = tk.randn(shape=(7, 4, 6, 5, 2, 8),
                         axes_names=('d', 'x', 'batch', 'left', 'c', 'b'),
                         network=net, dtype=torch.float64)
        node1['right'] ^ node2['left']
        
        for sum_out, names, equation in [
                ('c', ['x', 'batch', 'a', 'd_0', 'd_1', 'b'],
                 'caxrzd,exzrcb->xzadeb'),
                (['d', 'c'], ['x', 'batch', 'a', 'b'], 'caxrzd,dxzrcb->xzab')]:
            expected = torch.einsum(equation, node1.tensor, node2.tensor)
            for _ in range(2):
                result = tk.contract_between(node1, node2, keep='x',
                                             sum_out=sum_out, rescale=rescale)
                if rescale:
                    result, log_scale = result
                    shape = [1, 6] + [1] * (len(names) - 2)
                    value = result.tensor * log_scale.tensor.exp().view(shape)
                else:
                    value = result.tensor
                assert result.axes_names == names
                assert torch.allclose(value, expected)
    
    @pytest.mark.parametrize('rescale', [False, True])
    def test_only_summed_axis_shared(self, rescale):
        net = tk.TensorNetwork()
        node1 = tk.randn(shape=(2, 3), axes_names=('i', 'c'), network=net)
        node2 = tk.randn(shape=(3, 4), axes_names=('c', 'j'), network=net)
        result = node1.contract_between(node2, sum_out='c', rescale=rescale)
        value = result
        if rescale:
            result, log_scale = result
            assert log_scale.shape == ()
            value = result * log_scale.tensor.exp()
        assert result.axes_names == ['i', 'j']
        assert result['i'] is node1['i'] and result['j'] is node2['j']
        assert torch.allclose(value.tensor, node1.tensor @ node2.tensor)
    
    def test_contract_edges(self):
        # Only the selected edges are contracted, besides `sum_out`
        net = tk.TensorNetwork()
        node1 = tk.randn(shape=(2, 3, 4), axes_names=('c', 'a', 'b'),
                         network=net)
        node2 = tk.randn(shape=(2, 3, 4), axes_names=('c', 'a', 'b'),
                         network=net)
        edge = node1['a'] ^ node2['a']
        node1['b'] ^ node2['b']
        result = tk.contract_edges([edge], node1, node2, sum_out='c')
        assert result.axes_names == ['b_0', 'b_1']
        assert torch.allclose(result.tensor,
                              torch.einsum('cab,cad->bd',
                                           node1.tensor, node2.tensor))
    
    def test_keys(self):
        net = tk.TensorNetwork()
        node1 = tk.randn(shape=(2, 3), axes_names=('i', 'c'), network=net)
        node2 = tk.randn(shape=(4, 3), axes_names=('j', 'c'), network=net)
        summed = node1.contract_between(node2, sum_out='c')
        kept = node1.contract_between(node2, keep='c', sum_out=[])
        rescaled = node1.contract_between(node2, rescale=True)
        assert node1.contract_between(node2, sum_out=['c']) is summed
        assert node1.contract_between(node2, keep='c') is kept
        
        successors = node1.successors['contract_edges']
        assert {key: successor.child for key, successor in
                successors.items()} == {
            (None, node1, node2, (), False, ('c',)): summed,
            (None, node1, node2, ('c',), False): kept,
            (None, node1, node2, (), True): rescaled}
        
        # Nothing to sum: as without the option
        with pytest.raises(ValueError, match='No batch edges, kept edges'):
            node1.contract_between(node2, sum_out=[])
    
    def test_errors(self):
        net = tk.TensorNetwork()
        node1 = tk.randn(shape=(5, 3, 4, 2), axes_names=('batch', 'x', 'y', 'c'),
                         network=net)
        node2 = tk.randn(shape=(5, 2, 4, 2), axes_names=('batch', 'x', 'y', 'c'),
                         network=net)
        node1['y'] ^ node2['y']
        
        with pytest.raises(ValueError, match='"x" should have the same size'):
            tk.contract_between(node1, node2, sum_out='x')
        with pytest.raises(ValueError, match='"w" should be a dangling axis'):
            tk.contract_between(node1, node2, sum_out='w')
        with pytest.raises(ValueError, match='"y" should be a dangling axis'):
            tk.contract_between(node1, node2, sum_out='y')
        with pytest.raises(ValueError, match='"c" cannot be in both `keep` '
                                             'and `sum_out`'):
            tk.contract_between(node1, node2, keep='c', sum_out=['c'])
        with pytest.raises(ValueError, match='Batch axis "batch" cannot be in '
                                             '`sum_out`'):
            tk.contract_between(node1, node2, sum_out=['c', 'batch'])
        assert net.resultant_nodes == dict()
        
        node3 = tk.randn(shape=(5, 2, 2), axes_names=('c', 'i', 'j'),
                         network=net)
        edge = node3['i'] ^ node3['j']
        with pytest.raises(ValueError, match='`sum_out` cannot be used to '
                                             'contract a node with itself'):
            tk.contract_edges([edge], node3, node3, sum_out='c')
        
        for sum_out in (3, [3]):
            with pytest.raises(TypeError, match='`sum_out`'):
                tk.contract_between(node1, node2, sum_out=sum_out)


class TestMergeSplitEdge:  # MARK: TestMergeSplitEdge

    def test_merge_dangling_edges_and_split_from_node(self):
        net = tk.TensorNetwork()
        tensor = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        node = tk.Node(axes_names=('left', 'input', 'right'),
                       name='node',
                       network=net,
                       tensor=tensor)

        result = node.merge_edges([node['left'], node['right']])

        assert result.shape == (8, 3)
        assert result.axes_names == ['merged', 'input']
        assert torch.equal(result.tensor,
                           tensor.permute(0, 2, 1).reshape(8, 3))
        assert result['merged'].is_dangling()
        assert result['input'] == node['input']
        assert result.is_resultant()
        assert len(net.resultant_nodes) == 1

        args = (tuple([node['left'], node['right']]),)
        assert node.successors['merge_edges'][args].child == result

        repeated = node.merge_edges([node['left'], node['right']])
        assert repeated == result

        split = result.split_edge(result['merged'], (2, 4))

        assert split.shape == (2, 4, 3)
        assert split.axes_names == ['split_0', 'split_1', 'input']
        assert torch.equal(split.tensor, result.tensor.reshape(2, 4, 3))
        assert split['split_0'].is_dangling()
        assert split['split_1'].is_dangling()
        assert split['input'] == node['input']
        assert len(net.resultant_nodes) == 2

        args = (result['merged'], tuple([2, 4]))
        assert result.successors['split_edge'][args].child == split

        repeated = result.split_edge(result['merged'], (2, 4))
        assert repeated == split

    def test_merge_connected_edges_with_reversed_orientation(self):
        net = tk.TensorNetwork()
        tensor1 = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        tensor2 = torch.arange(40, dtype=torch.float32).reshape(5, 4, 2)
        node1 = tk.Node(axes_names=('left', 'input', 'right'),
                        name='node1',
                        network=net,
                        tensor=tensor1)
        node2 = tk.Node(axes_names=('other', 'right', 'left'),
                        name='node2',
                        network=net,
                        tensor=tensor2)

        edge_left = node1['left'] ^ node2['left']
        edge_right = node2['right'] ^ node1['right']

        new_node1, new_node2 = node1.merge_edges([edge_left, edge_right])

        assert new_node1.shape == (8, 3)
        assert new_node1.axes_names == ['merged', 'input']
        assert torch.equal(new_node1.tensor,
                           tensor1.permute(0, 2, 1).reshape(8, 3))

        assert new_node2.shape == (5, 8)
        assert new_node2.axes_names == ['other', 'merged']
        assert torch.equal(new_node2.tensor,
                           tensor2.permute(0, 2, 1).reshape(5, 8))

        assert new_node1['merged'] == new_node2['merged']
        assert new_node1['input'] == node1['input']
        assert new_node2['other'] == node2['other']
        assert len(net.resultant_nodes) == 2

        args = (tuple([edge_left, edge_right]),)
        assert node1.successors['merge_edges'][args].child == [
            new_node1, new_node2]
        assert node2.successors == dict()

        repeated_node1, repeated_node2 = tk.merge_edges([edge_left,
                                                         edge_right])
        assert repeated_node1 == new_node1
        assert repeated_node2 == new_node2

    def test_split_connected_edge_from_edge(self):
        net = tk.TensorNetwork()
        tensor1 = torch.arange(36, dtype=torch.float32).reshape(2, 6, 3)
        tensor2 = torch.arange(30, dtype=torch.float32).reshape(6, 5)
        node1 = tk.Node(axes_names=('left', 'bond', 'right'),
                        name='node1',
                        network=net,
                        tensor=tensor1)
        node2 = tk.Node(axes_names=('bond', 'output'),
                        name='node2',
                        network=net,
                        tensor=tensor2)

        edge = node1['bond'] ^ node2['bond']
        new_node1, new_node2 = edge.split_edge((2, 3))

        assert new_node1.shape == (2, 2, 3, 3)
        assert new_node1.axes_names == ['left', 'split_0',
                                        'split_1', 'right']
        assert torch.equal(new_node1.tensor, tensor1.reshape(2, 2, 3, 3))

        assert new_node2.shape == (2, 3, 5)
        assert new_node2.axes_names == ['split_0', 'split_1', 'output']
        assert torch.equal(new_node2.tensor, tensor2.reshape(2, 3, 5))

        assert new_node1['split_0'] == new_node2['split_0']
        assert new_node1['split_1'] == new_node2['split_1']
        assert new_node1['left'] == node1['left']
        assert new_node1['right'] == node1['right']
        assert new_node2['output'] == node2['output']

        args = (edge, tuple([2, 3]))
        assert node1.successors['split_edge'][args].child == [
            new_node1, new_node2]
        assert node2.successors == dict()

        repeated_node1, repeated_node2 = edge.split_edge((2, 3))
        assert repeated_node1 == new_node1
        assert repeated_node2 == new_node2

    def test_merge_and_split_loop_edges(self):
        net = tk.TensorNetwork()
        tensor = torch.arange(36, dtype=torch.float32).reshape(2, 3, 2, 3)
        node = tk.Node(axes_names=('left', 'up', 'right', 'down'),
                       name='node',
                       network=net,
                       tensor=tensor)

        edge1 = node['left'] ^ node['right']
        edge2 = node['up'] ^ node['down']

        new_node1, new_node2 = node.merge_edges([edge1, edge2])

        assert new_node1 == new_node2
        assert new_node1.shape == (6, 6)
        assert new_node1.axes_names == ['merged_0', 'merged_1']
        assert torch.equal(new_node1.tensor, tensor.reshape(6, 6))
        assert new_node1[0] == new_node1[1]
        assert new_node1[0].node1 == new_node1
        assert new_node1[0].node2 == new_node1
        assert len(net.resultant_nodes) == 1

        args = (tuple([edge1, edge2]),)
        assert node.successors['merge_edges'][args].child == new_node1

        repeated_node1, repeated_node2 = tk.merge_edges([edge1, edge2])
        assert repeated_node1 == new_node1
        assert repeated_node2 == new_node1

        split_node1, split_node2 = new_node1.split_edge(new_node1[0], (2, 3))

        assert split_node1 == split_node2
        assert split_node1.shape == (2, 3, 2, 3)
        assert split_node1.axes_names == ['split_0', 'split_1',
                                          'split_2', 'split_3']
        assert torch.equal(split_node1.tensor,
                           new_node1.tensor.reshape(2, 3, 2, 3))
        assert split_node1[0] == split_node1[2]
        assert split_node1[1] == split_node1[3]
        assert len(net.resultant_nodes) == 2

        args = (new_node1[0], tuple([2, 3]))
        assert new_node1.successors['split_edge'][args].child == split_node1

        repeated_split1, repeated_split2 = tk.split_edge(new_node1[0], (2, 3))
        assert repeated_split1 == split_node1
        assert repeated_split2 == split_node1

    def test_merge_split_edge_errors(self):
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(2, 3),
                        axes_names=('left', 'right'),
                        name='node1',
                        network=net,
                        init_method='randn')
        node2 = tk.Node(shape=(3, 4),
                        axes_names=('left', 'right'),
                        name='node2',
                        network=net,
                        init_method='randn')
        node3 = tk.Node(shape=(5,),
                        axes_names=('other',),
                        name='node3',
                        network=net,
                        init_method='randn')

        edge = node1['right'] ^ node2['left']

        with pytest.raises(ValueError):
            tk.merge_edges([node1['left'], edge])

        with pytest.raises(ValueError):
            tk.split_edge(edge, (2, 2))

        with pytest.raises(ValueError):
            node1.merge_edges([node3['other']])

        with pytest.raises(ValueError):
            node1.split_edge(node3['other'], (5,))

    def test_merge_edges_trace_replay(self):
        class Net(tk.TensorNetwork):

            def __init__(self):
                super().__init__()
                self.node1 = tk.Node(shape=(2, 3, 7),
                                     axes_names=('left', 'right', 'input'),
                                     name='node1',
                                     network=self,
                                     init_method='randn')
                self.node2 = tk.Node(shape=(2, 3, 5),
                                     axes_names=('left', 'right', 'output'),
                                     name='node2',
                                     network=self,
                                     init_method='randn')
                self.edge1 = self.node1['left'] ^ self.node2['left']
                self.edge2 = self.node1['right'] ^ self.node2['right']

            def contract(self):
                node1, node2 = self.node1.merge_edges([self.edge1,
                                                        self.edge2])
                return node1 @ node2

        net = Net()

        result1 = net()
        result2 = net()

        assert result1.shape == (7, 5)
        assert torch.equal(result1, result2)
        assert len(net.resultant_nodes) == 3

        net.trace()
        result3 = net()

        assert result3.shape == (7, 5)
        assert net.free_intermediates

    def test_merge_dangling_edges_in_place(self):
        net = tk.TensorNetwork()
        tensor = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        node = tk.Node(axes_names=('left', 'input', 'right'),
                       name='node',
                       network=net,
                       tensor=tensor)

        result = node.merge_edges_([node['left'], node['right']])

        assert result.shape == (8, 3)
        assert result.axes_names == ['merged', 'input']
        assert result.name == 'node'
        assert torch.equal(result.tensor,
                           tensor.permute(0, 2, 1).reshape(8, 3))
        assert result.network == net
        assert node.network is None
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0
        assert node.successors == dict()

    def test_split_dangling_edge_in_place_from_node(self):
        net = tk.TensorNetwork()
        tensor = torch.arange(24, dtype=torch.float32).reshape(8, 3)
        node = tk.Node(axes_names=('merged', 'input'),
                       name='node',
                       network=net,
                       tensor=tensor)

        result = node.split_edge_(node['merged'], (2, 4))

        assert result.shape == (2, 4, 3)
        assert result.axes_names == ['split_0', 'split_1', 'input']
        assert result.name == 'node'
        assert torch.equal(result.tensor, tensor.reshape(2, 4, 3))
        assert result.network == net
        assert node.network is None
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0
        assert node.successors == dict()

    def test_top_level_in_place_forms(self):
        net = tk.TensorNetwork()
        tensor = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        node = tk.Node(axes_names=('left', 'input', 'right'),
                       name='node',
                       network=net,
                       tensor=tensor)

        merged = tk.merge_edges_([node['left'], node['right']])

        assert merged.shape == (8, 3)
        assert node.network is None

        split = tk.split_edge_(merged['merged'], (2, 4))

        assert split.shape == (2, 4, 3)
        assert split.name == 'node'
        assert merged.network is None
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

    def test_merge_connected_edges_in_place(self):
        net = tk.TensorNetwork()
        tensor1 = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        tensor2 = torch.arange(40, dtype=torch.float32).reshape(5, 4, 2)
        node1 = tk.Node(axes_names=('left', 'input', 'right'),
                        name='node1',
                        network=net,
                        tensor=tensor1)
        node2 = tk.Node(axes_names=('other', 'right', 'left'),
                        name='node2',
                        network=net,
                        tensor=tensor2)

        edge_left = node1['left'] ^ node2['left']
        edge_right = node2['right'] ^ node1['right']

        new_node1, new_node2 = node1.merge_edges_([edge_left, edge_right])

        assert new_node1.shape == (8, 3)
        assert new_node2.shape == (5, 8)
        assert new_node1.name == 'node1'
        assert new_node2.name == 'node2'
        assert new_node1['merged'] == new_node2['merged']
        assert torch.equal(new_node1.tensor,
                           tensor1.permute(0, 2, 1).reshape(8, 3))
        assert torch.equal(new_node2.tensor,
                           tensor2.permute(0, 2, 1).reshape(5, 8))
        assert node1.network is None
        assert node2.network is None
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0
        assert node1.successors == dict()
        assert node2.successors == dict()

    def test_split_connected_edge_in_place_from_edge(self):
        net = tk.TensorNetwork()
        tensor1 = torch.arange(36, dtype=torch.float32).reshape(2, 6, 3)
        tensor2 = torch.arange(30, dtype=torch.float32).reshape(6, 5)
        node1 = tk.Node(axes_names=('left', 'bond', 'right'),
                        name='node1',
                        network=net,
                        tensor=tensor1)
        node2 = tk.Node(axes_names=('bond', 'output'),
                        name='node2',
                        network=net,
                        tensor=tensor2)

        edge = node1['bond'] ^ node2['bond']
        new_node1, new_node2 = edge.split_edge_((2, 3))

        assert new_node1.shape == (2, 2, 3, 3)
        assert new_node2.shape == (2, 3, 5)
        assert new_node1.name == 'node1'
        assert new_node2.name == 'node2'
        assert new_node1['split_0'] == new_node2['split_0']
        assert new_node1['split_1'] == new_node2['split_1']
        assert torch.equal(new_node1.tensor, tensor1.reshape(2, 2, 3, 3))
        assert torch.equal(new_node2.tensor, tensor2.reshape(2, 3, 5))
        assert node1.network is None
        assert node2.network is None
        assert len(net.leaf_nodes) == 2
        assert len(net.resultant_nodes) == 0
        assert node1.successors == dict()
        assert node2.successors == dict()

    def test_merge_and_split_loop_edges_in_place(self):
        net = tk.TensorNetwork()
        tensor = torch.arange(36, dtype=torch.float32).reshape(2, 3, 2, 3)
        node = tk.Node(axes_names=('left', 'up', 'right', 'down'),
                       name='node',
                       network=net,
                       tensor=tensor)

        edge1 = node['left'] ^ node['right']
        edge2 = node['up'] ^ node['down']

        new_node1, new_node2 = node.merge_edges_([edge1, edge2])

        assert new_node1 == new_node2
        assert new_node1.shape == (6, 6)
        assert new_node1.name == 'node'
        assert new_node1[0] == new_node1[1]
        assert node.network is None
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0

        merged_tensor = new_node1.tensor
        split_node1, split_node2 = new_node1.split_edge_(new_node1[0],
                                                         (2, 3))

        assert split_node1 == split_node2
        assert split_node1.shape == (2, 3, 2, 3)
        assert split_node1.name == 'node'
        assert split_node1[0] == split_node1[2]
        assert split_node1[1] == split_node1[3]
        assert torch.equal(split_node1.tensor,
                           merged_tensor.reshape(2, 3, 2, 3))
        assert new_node1.network is None
        assert len(net.leaf_nodes) == 1
        assert len(net.resultant_nodes) == 0


class TestStackUnbind:  # MARK: TestStackUnbind

    def _assert_stack_info(self, stack, expected_cls, address, node_ref):
        # Every stack/unbind test checks the same metadata contract.
        assert isinstance(stack, expected_cls)
        assert stack.axes_names == ['stack', 'left', 'input', 'right']
        assert stack._tensor_info['address'] == address
        assert stack._tensor_info['node_ref'] == node_ref

    def _assert_nodes_match(self, nodes, reference_nodes, address, node_ref,
                            shapes=None):
        for i, node in enumerate(nodes):
            assert torch.equal(node.tensor, reference_nodes[i].tensor)
            if shapes is not None:
                assert node.shape == shapes[i]
            assert node._tensor_info['address'] == address(node)
            assert node._tensor_info['node_ref'] == node_ref

    def _assert_original_nodes_after_stack(self, nodes, stack, auto_stack,
                                           shapes=None):
        # Original nodes either keep their own storage or become views of the
        # stack depending on auto_stack.
        for i, node in enumerate(nodes):
            expected_address = None if auto_stack else node.name
            expected_ref = stack if auto_stack else None
            assert node._tensor_info['address'] == expected_address
            assert node._tensor_info['node_ref'] == expected_ref

            if shapes is not None:
                assert node.shape == shapes[i]
                for j in range(node.ndim):
                    assert shapes[i][j] <= stack.shape[j + 1]

    def _run_stack_roundtrip(self, nodes, initial_stack_cls, auto_stack,
                             auto_unbind, shapes=None):
        # Roundtrip stack -> unbind -> stack, optionally checking ragged shapes.
        def node_name(node):
            return node.name

        stack = tk.stack(nodes)
        self._assert_stack_info(stack, initial_stack_cls, stack.name, None)
        self._assert_original_nodes_after_stack(nodes, stack, auto_stack, shapes)

        unbound = tk.unbind(stack)
        unbound_address = (lambda _: None) if auto_unbind else node_name
        unbound_ref = stack if auto_unbind else None
        self._assert_nodes_match(unbound, nodes, unbound_address, unbound_ref, shapes)

        restack = tk.stack(unbound)
        restack_address = None if auto_unbind else restack.name
        restack_ref = stack if auto_unbind else None
        self._assert_stack_info(restack, tk.StackNode, restack_address, restack_ref)
        self._assert_nodes_match(unbound, nodes, unbound_address, unbound_ref, shapes)

        if shapes is not None:
            reunbound = tk.unbind(restack)
            self._assert_nodes_match(reunbound, nodes, unbound_address, unbound_ref,
                                     shapes)

    def _run_irregular_roundtrip(self, nodes, shapes, initial_stack_cls,
                                 auto_stack):
        # Irregular re-stacking exercises the index mode used when only a subset
        # of unbound nodes is stacked back together.
        stack = tk.stack(nodes)
        self._assert_stack_info(stack, initial_stack_cls, stack.name, None)
        if auto_stack:
            for node in nodes:
                assert node._tensor_info['address'] is None
                assert node._tensor_info['node_ref'] == stack
        else:
            for node in nodes:
                assert node._tensor_info['address'] == node.name
                assert node._tensor_info['node_ref'] is None

        unbound = tk.unbind(stack)
        self._assert_nodes_match(unbound, nodes, lambda _: None, stack, shapes)

        restack = tk.stack(unbound[::2])
        self._assert_stack_info(restack, tk.StackNode, None, stack)
        assert restack._tensor_info['index'][0] == slice(0, len(nodes) - 1, 2)

        even_index = list(range(0, len(nodes), 2))
        reunbound = tk.unbind(restack)
        self._assert_nodes_match(
            reunbound,
            [nodes[i] for i in even_index],
            lambda _: None,
            stack,
            [shapes[i] for i in even_index],
        )

        all_index = list(range(1, len(nodes), 2)) + even_index
        restack_all = tk.stack(unbound[1::2] + reunbound)
        self._assert_stack_info(restack_all, tk.StackNode, None, stack)
        assert restack_all._tensor_info['index'] == (all_index,)

        reunbound_all = tk.unbind(restack_all)
        self._assert_nodes_match(
            reunbound_all,
            [nodes[i] for i in all_index],
            lambda _: None,
            stack,
            [shapes[i] for i in all_index],
        )

    @pytest.fixture
    def setup(self):
        net = tk.TensorNetwork()
        nodes = []
        for _ in range(10):
            node = tk.Node(shape=(2, 5, 2),
                           axes_names=('left', 'input', 'right'),
                           network=net,
                           init_method='randn')
            nodes.append(node)

        for i in range(9):
            nodes[i]['right'] ^ nodes[i + 1]['left']
        nodes[9]['right'] ^ nodes[0]['left']

        return net, nodes

    @pytest.mark.parametrize('auto_stack,auto_unbind', STACK_AUTO_CASES)
    def test_stack_all_leaf_all_non_param(self, setup, auto_stack, auto_unbind):
        # Cover all memory-management combinations for regular non-param stacks.
        net, nodes = setup

        net.auto_stack = auto_stack
        net.auto_unbind = auto_unbind

        for _ in range(2):
            self._run_stack_roundtrip(nodes, tk.StackNode, auto_stack, auto_unbind)

    @pytest.fixture
    def setup_param(self):
        net = tk.TensorNetwork()
        nodes = []
        for _ in range(10):
            node = tk.ParamNode(shape=(2, 5, 2),
                                axes_names=('left', 'input', 'right'),
                                network=net,
                                init_method='randn')
            nodes.append(node)

        for i in range(9):
            nodes[i]['right'] ^ nodes[i + 1]['left']
        nodes[9]['right'] ^ nodes[0]['left']

        return net, nodes

    @pytest.mark.parametrize('auto_stack,auto_unbind', STACK_AUTO_CASES)
    def test_stack_all_leaf_all_param(self, setup_param, auto_stack,
                                      auto_unbind):
        # ParamNode stacks share the same invariants, but the initial stack type
        # changes when auto-stacking is enabled.
        net, nodes = setup_param

        net.auto_stack = auto_stack
        net.auto_unbind = auto_unbind

        initial_cls = tk.ParamStackNode if auto_stack else tk.StackNode
        for _ in range(2):
            self._run_stack_roundtrip(nodes, initial_cls, auto_stack, auto_unbind)

    @pytest.fixture
    def setup_diff_shapes(self):
        net = tk.TensorNetwork()
        nodes = []
        input_edges = []
        for i in range(10):
            shape = torch.arange(i + 2, i + 5).int().tolist()
            node = tk.ParamNode(shape=shape,
                                axes_names=('left', 'input', 'right'),
                                network=net,
                                init_method='randn')
            nodes.append(node)
            input_edges.append(node['input'])

        shapes = []
        for i in range(9):
            nodes[i]['right'].change_size(nodes[i + 1]['left'].size())
            shapes.append(nodes[i].shape)
            nodes[i]['right'] ^ nodes[i + 1]['left']

        nodes[9]['right'].change_size(nodes[0]['left'].size())
        shapes.append(nodes[9].shape)
        nodes[9]['right'] ^ nodes[0]['left']

        net.set_data_nodes(input_edges, 1)

        return net, nodes, shapes

    @pytest.mark.parametrize('auto_stack,auto_unbind', STACK_AUTO_CASES)
    def test_stack_diff_shapes_all_leaf_all_param(self, setup_diff_shapes,
                                                  auto_stack, auto_unbind):
        # Verify the same roundtrip when the stacked tensors need shape padding.
        net, nodes, shapes = setup_diff_shapes

        net.auto_stack = auto_stack
        net.auto_unbind = auto_unbind

        initial_cls = tk.ParamStackNode if auto_stack else tk.StackNode
        for _ in range(2):
            self._run_stack_roundtrip(nodes, initial_cls, auto_stack,
                                      auto_unbind, shapes)

    @pytest.mark.parametrize('auto_stack', AUTO_BOOL_CASES)
    def test_stack_irregular_all_leaf_all_param(self, setup_diff_shapes,
                                                auto_stack):
        # Index mode is only meaningful together with auto_unbind.
        net, nodes, shapes = setup_diff_shapes

        net.auto_stack = auto_stack
        net.auto_unbind = True

        initial_cls = tk.ParamStackNode if auto_stack else tk.StackNode
        for _ in range(2):
            self._run_irregular_roundtrip(nodes, shapes, initial_cls, auto_stack)

    def test_error_stack_stacks(self):
        net = tk.TensorNetwork()
        nodes = []
        for _ in range(5):
            node = tk.Node(shape=(3, 2),
                           axes_names=('input', 'output'),
                           name='node',
                           network=net,
                           init_method='randn')
            nodes.append(node)

        stack_node = tk.stack(nodes)

        # Cannot stack stacks
        with pytest.raises(TypeError):
            stack_node2 = tk.stack([stack_node])

    def test_error_stack_empty_list(self):
        with pytest.raises(ValueError):
            stack_node = tk.stack([])

    def test_connect_stacks(self):
        net = tk.TensorNetwork()
        nodes = []
        input_edges = []
        for _ in range(5):
            node = tk.Node(shape=(3, 3, 2),
                           axes_names=('input', 'input', 'output'),
                           name='node',
                           network=net,
                           init_method='randn')
            nodes.append(node)
            input_edges += [node['input_0'], node['input_1']]

        net.set_data_nodes(input_edges, 1)
        data = torch.randn(100, 2 * 5, 3)
        net.add_data(data)

        stack_node = tk.stack(nodes)
        stack_input_0 = tk.stack(
            [node.neighbours('input_0') for node in nodes])
        stack_input_1 = tk.stack(
            [node.neighbours('input_1') for node in nodes])
        stackedge1 = stack_node['input_0'] ^ stack_input_0['feature']
        stackedge2 = stack_node['input_1'] ^ stack_input_1['feature']

        assert isinstance(stackedge1, tk.StackEdge)
        assert isinstance(stackedge2, tk.StackEdge)

    def test_connect_stack_with_no_stack(self):
        net = tk.TensorNetwork()
        nodes = []
        for _ in range(5):
            node = tk.Node(shape=(3, 2),
                           axes_names=('input', 'output'),
                           name='node',
                           network=net,
                           init_method='randn')
            nodes.append(node)

        stack_node = tk.stack(nodes)

        node = tk.Node(shape=(3,),
                       axes_names=('feature',),
                       name='node',
                       network=net,
                       init_method='randn')

        # Cannot connect a (Param)StackNode with a (Param)Node
        with pytest.raises(TypeError):
            stack_node['input'] ^ node['feature']

    def test_connect_disconnected_stacks(self):
        net = tk.TensorNetwork()

        nodes1 = []
        for _ in range(5):
            node = tk.Node(shape=(3, 2),
                           axes_names=('left', 'right'),
                           name='node',
                           network=net,
                           init_method='randn')
            nodes1.append(node)

        nodes2 = []
        for _ in range(5):
            node = tk.Node(shape=(2, 4),
                           axes_names=('left', 'right'),
                           name='node',
                           network=net,
                           init_method='randn')
            nodes2.append(node)

        stack_node1 = tk.stack(nodes1)
        stack_node2 = tk.stack(nodes2)

        # Cannot connect a (Param)StackEdges that were
        # not previously connected (outside the stacks)
        with pytest.raises(ValueError):
            stack_node1['right'] ^ stack_node2['left']

        for i in range(5):
            nodes1[i]['right'] ^ nodes2[i]['left']

        # We still cannot connect these stacks because we created
        # StackEdges that don't "know" that the nodes' edges are now connected
        with pytest.raises(ValueError):
            stack_node1['right'] ^ stack_node2['left']

        # We have to delete resultant nodes, because otherwise stack operations
        # will be repeated, using the disconnected edges
        net.reset()

        # Now we can connect them
        stack_node1 = tk.stack(nodes1)
        stack_node2 = tk.stack(nodes2)
        stack_node1['right'] ^ stack_node2['left']

    def test_einsum_with_stacks(self):
        net = tk.TensorNetwork()
        nodes = []
        input_edges = []
        for _ in range(5):
            node = tk.Node(shape=(3, 3, 2),
                           axes_names=('input', 'input', 'output'),
                           name='node',
                           network=net,
                           init_method='randn')
            nodes.append(node)
            input_edges += [node['input_0'], node['input_1']]

        net.set_data_nodes(input_edges, 1)
        data = torch.randn(100, 2 * 5, 3)
        net.add_data(data)

        stack_node = tk.stack(nodes)
        stack_input_0 = tk.stack(
            [node.neighbours('input_0') for node in nodes])
        stack_input_1 = tk.stack(
            [node.neighbours('input_1') for node in nodes])
        stack_node['input_0'] ^ stack_input_0['feature']
        stack_node['input_1'] ^ stack_input_1['feature']

        stack_result = tk.einsum(
            'sijk,sbi,sbj->sbk', stack_node, stack_input_0, stack_input_1)
        assert stack_result.shape == (5, 100, 2)

        unbound_nodes = tk.unbind(stack_result)
        assert len(unbound_nodes) == 5
        assert unbound_nodes[0].shape == (100, 2)

        second_stack = tk.stack(unbound_nodes[0::2])
        assert second_stack.shape == (3, 100, 2)

        # Repeat operations second time
        stack_node = tk.stack(nodes)
        stack_input_0 = tk.stack(
            [node.neighbours('input_0') for node in nodes])
        stack_input_1 = tk.stack(
            [node.neighbours('input_1') for node in nodes])
        stack_node['input_0'] ^ stack_input_0['feature']
        stack_node['input_1'] ^ stack_input_1['feature']

        stack_result = tk.einsum(
            'sijk,sbi,sbj->sbk', stack_node, stack_input_0, stack_input_1)
        assert stack_result.shape == (5, 100, 2)

        nodes = tk.unbind(stack_result)
        assert len(nodes) == 5
        assert nodes[0].shape == (100, 2)

        second_stack = tk.stack(unbound_nodes[0::2])
        assert second_stack.shape == (3, 100, 2)

    def test_einsum_with_paramstacks(self):
        net = tk.TensorNetwork()
        nodes = []
        input_edges = []
        for _ in range(5):
            node = tk.ParamNode(shape=(3, 3, 2),
                                axes_names=('input', 'input', 'output'),
                                name='node',
                                network=net,
                                init_method='randn')
            nodes.append(node)
            input_edges += [node['input_0'], node['input_1']]
        net.set_data_nodes(input_edges, 1)
        data = torch.randn(100, 2 * 5, 3)
        net.add_data(data)

        net._contracting = True
        stack_node = tk.stack(nodes)
        stack_input_0 = tk.stack(
            [node.neighbours('input_0') for node in nodes])
        stack_input_1 = tk.stack(
            [node.neighbours('input_1') for node in nodes])
        stack_node['input_0'] ^ stack_input_0['feature']
        stack_node['input_1'] ^ stack_input_1['feature']

        stack_result = tk.einsum(
            'sijk,sbi,sbj->sbk', stack_node, stack_input_0, stack_input_1)
        assert stack_result.shape == (5, 100, 2)

        unbound_nodes = tk.unbind(stack_result)
        assert len(unbound_nodes) == 5
        assert unbound_nodes[0].shape == (100, 2)

        second_stack = tk.stack(unbound_nodes[0::2])
        assert second_stack.shape == (3, 100, 2)

        # Repeat operations second time
        stack_node = tk.stack(nodes)
        stack_input_0 = tk.stack(
            [node.neighbours('input_0') for node in nodes])
        stack_input_1 = tk.stack(
            [node.neighbours('input_1') for node in nodes])
        stack_node['input_0'] ^ stack_input_0['feature']
        stack_node['input_1'] ^ stack_input_1['feature']

        stack_result = tk.einsum(
            'sijk,sbi,sbj->sbk', stack_node, stack_input_0, stack_input_1)
        assert stack_result.shape == (5, 100, 2)

        nodes = tk.unbind(stack_result)
        assert len(nodes) == 5
        assert nodes[0].shape == (100, 2)

        second_stack = tk.stack(unbound_nodes[0::2])
        assert second_stack.shape == (3, 100, 2)

    def test_einsum_autoconnect_stacks(self):
        # If stack edges are not connected, but they should,
        # we connect them in einsum
        net = tk.TensorNetwork()
        nodes = []
        input_edges = []
        for i in range(5):
            node = tk.Node(shape=(3, 3, 2),
                           axes_names=('input', 'input', 'output'),
                           name='node',
                           network=net,
                           init_method='randn')
            nodes.append(node)
            input_edges += [node['input_0'], node['input_1']]
        net.set_data_nodes(input_edges, 1)
        data = torch.randn(100, 2 * 5, 3)
        net.add_data(data)

        stack_node = tk.stack(nodes)
        stack_input_0 = tk.stack(
            [node.neighbours('input_0') for node in nodes])
        stack_input_1 = tk.stack(
            [node.neighbours('input_1') for node in nodes])
        # No need to reconnect stacks if we are using einsum

        stack_result = tk.einsum(
            'sijk,sbi,sbj->sbk', stack_node, stack_input_0, stack_input_1)
        assert stack_result.shape == (5, 100, 2)

        nodes = tk.unbind(stack_result)
        assert len(nodes) == 5
        assert nodes[0].shape == (100, 2)

        # Error is raised if the nodes' edges were not previously connected
        net = tk.TensorNetwork()

        nodes1 = []
        for _ in range(5):
            node = tk.Node(shape=(3, 2),
                           axes_names=('left', 'right'),
                           name='node',
                           network=net,
                           init_method='randn')
            nodes1.append(node)

        nodes2 = []
        for _ in range(5):
            node = tk.Node(shape=(2, 4),
                           axes_names=('left', 'right'),
                           name='node',
                           network=net,
                           init_method='randn')
            nodes2.append(node)

        stack_node1 = tk.stack(nodes1)
        stack_node2 = tk.stack(nodes2)

        with pytest.raises(ValueError):
            stack_result = tk.einsum('slr,srj->slj', stack_node1, stack_node2)

    def test_einsum_stack_and_no_stack(self):
        net = tk.TensorNetwork()
        nodes = []
        for _ in range(5):
            node = tk.Node(shape=(3, 2),
                           axes_names=('input', 'output'),
                           name='node',
                           network=net,
                           init_method='randn')
            nodes.append(node)

        stack_node = tk.stack(nodes)

        node = tk.Node(shape=(3,),
                       axes_names=('feature',),
                       name='node',
                       network=net,
                       init_method='randn')

        # Cannot operate (Param)StackNodes with (Param)Nodes in einsum. In fact,
        # einsum operands have to be connected if they share a subscript, but
        # we cannot connect StackNodes and Nodes, so this is avoided even before
        # taking care of it in einsum
        with pytest.raises(ValueError):
            stack_result = tk.einsum('sio,i->so', stack_node, node)

    def test_unbind_no_stack(self):
        node = tk.Node(shape=(10, 2),
                       axes_names=('batch', 'output'),
                       init_method='randn')

        # Cannot unbind a node that is not a (Param)StackNode
        with pytest.raises(TypeError):
            result = tk.unbind(node)
    
    def test_unbind_stack_rank_0_tensors(self):
        net = tk.TensorNetwork()
        net.auto_unbind = False
        
        nodes = []
        for _ in range(10):
            node = tk.Node(shape=tuple(),
                           axes_names=tuple(),
                           network=net,
                           init_method='randn')
            nodes.append(node)
        
        stack = tk.stack(nodes)
        result = tk.unbind(stack)
        assert len(result) == len(nodes)
        for node in result:
            assert node.shape == tuple()
            assert node.tensor.shape == tuple()
    
    def test_unbind_stack_rank_0_tensors_auto_unbind(self):
        net = tk.TensorNetwork()
        net.auto_unbind = True
        
        nodes = []
        for _ in range(10):
            node = tk.Node(shape=tuple(),
                           axes_names=tuple(),
                           network=net,
                           init_method='randn')
            nodes.append(node)
        
        stack = tk.stack(nodes)
        result = tk.unbind(stack)
        assert len(result) == len(nodes)
        for node in result:
            assert node.shape == tuple()
            assert node.tensor.shape == tuple()
        
        for _ in range(10):
            stack = tk.stack(result)
            result = tk.unbind(stack)
            assert len(result) == len(nodes)
            for node in result:
                assert node.shape == tuple()
                assert node.tensor.shape == tuple()
    
    def test_batches_auto_unbind(self):
        net = tk.TensorNetwork()
        net.auto_stack = False
        net.auto_unbind = False

        node1 = tk.Node(shape=(20, 30, 2),
                        axes_names=('batch1', 'batch2', 'output'),
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(20, 30, 2),
                        axes_names=('batch1', 'batch2', 'output'),
                        init_method='randn',
                        network=net)

        # Stack
        stack = tk.stack([node1, node2])

        # Unbind
        unbound = tk.unbind(stack)
        for aux_node in unbound:
            assert aux_node.shape == (20, 30, 2)

        # Repeat changing batches
        node1.tensor = torch.randn(25, 35, 2)
        node2.tensor = torch.randn(25, 35, 2)

        stack = tk.stack([node1, node2])
        unbound = tk.unbind(stack)
        for aux_node in unbound:
            assert aux_node.shape == (25, 35, 2)

    def test_batches_index_mode(self):
        net = tk.TensorNetwork()
        net.auto_stack = False
        net.auto_unbind = True

        node1 = tk.Node(shape=(20, 30, 2),
                        axes_names=('batch1', 'batch2', 'output'),
                        init_method='randn',
                        network=net)
        node2 = tk.Node(shape=(20, 30, 2),
                        axes_names=('batch1', 'batch2', 'output'),
                        init_method='randn',
                        network=net)

        # Stack
        stack = tk.stack([node1, node2])

        # Unbind
        unbound = tk.unbind(stack)
        for aux_node in unbound:
            assert aux_node.shape == (20, 30, 2)

        # Repeat changing batches
        node1.tensor = torch.randn(25, 35, 2)
        node2.tensor = torch.randn(25, 35, 2)

        stack = tk.stack([node1, node2])
        unbound = tk.unbind(stack)
        for aux_node in unbound:
            assert aux_node.shape == (25, 35, 2)


class TestEinsum:  # MARK: TestEinsum

    @pytest.fixture
    def setup(self):
        net = tk.TensorNetwork(name='net')
        node1 = tk.Node(shape=(2, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        network=net,
                        init_method='randn')
        node2 = tk.Node(shape=(2, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        network=net,
                        init_method='randn')
        node1['left'] ^ node2['left']
        node1['right'] ^ node2['right']

        node3 = tk.Node(shape=(2, 5, 3),
                        axes_names=('left', 'input', 'right'),
                        init_method='randn')

        return node1, node2, node3

    def test_einsum_error_no_nodes(self):
        # Cannot operate if no nodes are provided
        with pytest.raises(ValueError):
            result = tk.einsum('lir,ljr,abc->ijabc')

    def test_einsum_error_diff_networks(self, setup):
        node1, node2, node3 = setup

        # Cannot operate with nodes in different networks
        assert node1.network != node3.network
        with pytest.raises(ValueError):
            result = tk.einsum('lir,ljr,abc->ijabc', node1, node2, node3)

    def test_einsum_error_string_with_arrow(self, setup):
        node1, node2, _ = setup

        # String should have correct format (should have inputs, arrow, outputs)
        with pytest.raises(ValueError):
            result = tk.einsum('lir,ljr', node1, node2)

    def test_einsum_error_correct_amount(self, setup):
        node1, node2, _ = setup

        # String should have the same amount of input nodes
        # as provided as arguments
        with pytest.raises(ValueError):
            result = tk.einsum('lir,ljr,mn->ij', node1, node2)

    def test_einsum_error_output_subscripts_in_input(self, setup):
        node1, node2, _ = setup

        # Output string should only contain subscripts
        # present in the input strings
        with pytest.raises(ValueError):
            result = tk.einsum('lir,ljr->ijk', node1, node2)

    def test_einsum_error_batch_edges(self, setup):
        node1, node2, _ = setup

        # Input edges act as batch edges according to the input string,
        # but they are not batch edges, since their names don't contain
        # the word 'batch'
        assert not node1['input'].is_batch()
        assert not node2['input'].is_batch()
        with pytest.raises(ValueError):
            result = tk.einsum('lir,lir->i', node1, node2)

        # All edges have to be batch edges not to raise the error
        node1['input'].axis1.name = 'batch'
        assert node1['batch'].is_batch()
        assert not node2['input'].is_batch()
        with pytest.raises(ValueError):
            result = tk.einsum('lbr,lbr->b', node1, node2)

        node2['input'].axis1.name = 'batch'
        assert node1['batch'].is_batch()
        assert node2['batch'].is_batch()
        result = tk.einsum('lbr,lbr->b', node1, node2)

    def test_einsum_error_connected_edges(self, setup):
        node1, node2, node3 = setup
        node3.network = node1.network

        # Subscripts that do not appear in the output script are understood
        # to represent connected edges that have to be contracted. If these
        # edges are not the same in both nodes, an error is raised
        assert node1['left'] != node3['left']
        assert node1['right'] != node3['right']
        with pytest.raises(ValueError):
            result = tk.einsum('lir,ljr->ij', node1, node3)

        # There is no problem if those disconnected edges are (Param)StackEdges
        # whose lists of edges are connected
        stack1 = tk.stack([node1])
        stack2 = tk.stack([node2])
        assert stack1['left'] != stack2['left']
        assert stack1['right'] != stack2['right']
        result = tk.einsum('slir,sljr->sij', stack1, stack2)

    def test_einsum(self):
        net = tk.TensorNetwork(name='net')
        node = tk.Node(shape=(5, 5, 5, 5, 2),
                       axes_names=('input', 'input', 'input',
                                   'input', 'output'),
                       network=net,
                       init_method='randn')
        net.set_data_nodes(node.edges[:-1], 1)
        data = torch.randn(10, 4, 5)
        net.add_data(data)

        out_node = tk.einsum('ijklm,bi,bj,bk,bl->bm', *
        ([node] + list(net.data_nodes.values())))
        assert out_node.shape == (10, 2)

        net = tk.TensorNetwork(name='net')
        node = tk.ParamNode(shape=(5, 5, 5, 5, 2),
                            axes_names=('input', 'input', 'input',
                                        'input', 'output'),
                            network=net,
                            init_method='randn')
        net.set_data_nodes(node.edges[:-1], 1)
        data = torch.randn(10, 4, 5)
        net.add_data(data)

        out_node = tk.einsum('ijklm,bi,bj,bk,bl->bm', *
        ([node] + list(net.data_nodes.values())))
        assert out_node.shape == (10, 2)

    def test_stacked_einsum_mps(self):
        # MPS
        net = tk.TensorNetwork()
        nodes = []
        input_edges = []
        for i in range(11):
            node = tk.Node(shape=(2, 5, 2),
                           axes_names=('left', 'input', 'right'),
                           network=net,
                           init_method='randn')
            nodes.append(node)
            if i != 5:
                input_edges.append(node['input'])
            else:
                node.get_axis('input').name = 'output'

        for i in range(10):
            net[f'node_{i}']['right'] ^ net[f'node_{i + 1}']['left']
        net['node_10']['right'] ^ net['node_0']['left']

        net.set_data_nodes(input_edges, 1)
        data = torch.randn(100, 10, 5)
        net.add_data(data)

        result_list = tk.stacked_einsum('lir,bi->lbr', nodes[:5] + nodes[6:],
                                        list(net.data_nodes.values()))
        result_list = result_list[:5] + [nodes[5]] + result_list[5:]

        node1 = result_list[0]
        for i in range(1, 11):
            node1 @= result_list[i]
        assert node1.shape == (100, 5)

        node2 = result_list[0]
        for i in range(1, 5):
            node2 = tk.einsum('lbr,rbs->lbs', node2, result_list[i])
        node2 = tk.einsum('lbr,ros->lbos', node2, result_list[5])
        for i in range(6, 11):
            node2 = tk.einsum('lbor,rbs->lbos', node2, result_list[i])
        node2 = tk.einsum('lbol->bo', node2)

        assert node2.shape == (100, 5)
        assert torch.allclose(node1.tensor, node2.tensor, rtol=1e-3, atol=1e-5)

    def test_aux(self):
        # MPS
        net = tk.TensorNetwork()
        node1 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'input', 'right'),
                        network=net,
                        init_method='randn')
        node2 = tk.Node(shape=(2, 5, 2),
                        axes_names=('left', 'input', 'right'),
                        network=net,
                        init_method='randn')
        node1['right'] ^ node2['left']

        net.set_data_nodes([node1['input'], node2['input']], 1)
        data = torch.randn(100, 2, 5)
        net.add_data(data)

        result_list = tk.stacked_einsum('lir,bi->lbr', [node1, node2],
                                        list(net.data_nodes.values()))

        node3 = result_list[0] @ result_list[1]
        node4 = tk.einsum('lbr,rbo->blo', result_list[0], result_list[1])

        assert torch.allclose(node3.tensor, node4.tensor)

    def test_stacked_einsum_param_mps(self):
        net = tk.TensorNetwork()
        nodes = []
        input_edges = []
        for i in range(11):
            node = tk.ParamNode(shape=(2, 5, 2),
                                axes_names=('left', 'input', 'right'),
                                network=net,
                                init_method='randn')
            nodes.append(node)
            if i != 5:
                input_edges.append(node['input'])
            else:
                node.get_axis('input').name = 'output'

        for i in range(10):
            net[f'paramnode_{i}']['right'] ^ net[f'paramnode_{i + 1}']['left']
        net['paramnode_10']['right'] ^ net['paramnode_0']['left']

        net.set_data_nodes(input_edges, 1)
        data = torch.randn(100, 10, 5)
        net.add_data(data)

        result_list = tk.stacked_einsum('lir,bi->lbr', nodes[:5] + nodes[6:],
                                        list(net.data_nodes.values()))
        result_list = result_list[:5] + [nodes[5]] + result_list[5:]

        node1 = result_list[0]
        for i in range(1, 11):
            node1 @= result_list[i]
        assert node1.shape == (100, 5)

        node2 = result_list[0]
        for i in range(1, 5):
            node2 = tk.einsum('lbr,rbs->lbs', node2, result_list[i])
        node2 = tk.einsum('lbr,ros->lbos', node2, result_list[5])
        for i in range(6, 11):
            node2 = tk.einsum('lbor,rbs->lbos', node2, result_list[i])
        node2 = tk.einsum('lbol->bo', node2)

        assert node2.shape == (100, 5)
        assert torch.allclose(node1.tensor, node2.tensor, atol=1e-7, rtol=1e-3)


@tk.operation
def scale_test_op(node, factor=2.):
    return (lambda tensor: tensor * factor), node.axes


@tk.operation
def renormalize_log_test_op(node, *, axis):
    axis_num = [node.get_axis_num(ax) for ax in axis]
    other_axes = [ax for ax in node.axes if ax.num not in axis_num]
    
    def kernel(tensor):
        norm = tensor.norm(dim=axis_num, keepdim=True)
        log_norm = norm.log()
        for num in sorted(axis_num, reverse=True):
            log_norm = log_norm.squeeze(num)
        return tensor / norm, log_norm
    
    return kernel, (node.axes, other_axes)


@tk.operation(name='weighted_sum_test_op')
def weighted_sum(nodes, weights):
    def kernel(*tensors):
        return sum([w * t for w, t in zip(weights, tensors)])
    return kernel, nodes[0].axes


@tk.operation
def matmul_test_op(node, matrix, axis):
    # New axis replaces ``axis``, multiplied by a fixed matrix
    axis_num = node.get_axis_num(axis)
    axes = node.axes[:axis_num] + ['new'] + node.axes[axis_num + 1:]
    
    def kernel(tensor):
        return tensor.movedim(axis_num, -1).matmul(matrix).movedim(-1, axis_num)
    
    return kernel, axes


class TestCustomOperation:  # MARK: TestCustomOperation
    
    def test_single_output(self):
        node1 = tk.randn(shape=(2, 3), axes_names=('left', 'right'))
        assert node1.successors == dict()
        
        node2 = scale_test_op(node1)
        assert node2.is_resultant()
        assert node2.name == 'scale_test_op'
        assert node2.axes_names == ['left', 'right']
        assert node2.edges == node1.edges
        assert torch.equal(node2.tensor, node1.tensor * 2.)
        assert 'scale_test_op' in tk.TensorNetwork.operations
        assert node1.network._seq_ops[-1] == ('scale_test_op', (node1, 2.))
        
        # Repeat, also with keyword and default arguments
        node3 = scale_test_op(node1, factor=2.)
        assert node3 is node2
        
        # Other arguments give other resultant nodes
        node4 = scale_test_op(node1, 3.)
        assert node4 is not node2
        assert torch.equal(node4.tensor, node1.tensor * 3.)
        
        # New tensor of the node is used in the next calls
        node1.tensor = torch.randn(2, 3)
        node5 = scale_test_op(node1)
        assert node5 is node2
        assert torch.equal(node5.tensor, node1.tensor * 2.)
    
    @pytest.mark.parametrize('param_node', [True, False])
    def test_several_outputs(self, param_node):
        node1 = tk.randn(shape=(2, 3, 4),
                         axes_names=('batch', 'left', 'right'),
                         param_node=param_node)
        
        node2, log_norm = renormalize_log_test_op(node1, axis=['left', 'right'])
        assert node2.axes_names == ['batch', 'left', 'right']
        assert log_norm.axes_names == ['batch']
        assert log_norm['batch'] is node1['batch']
        assert torch.allclose(node2.tensor * log_norm.tensor.exp()[:, None, None],
                              node1.tensor)
        
        # Lists are turned into tuples
        assert node1.successors['renormalize_log_test_op'][
            (node1, ('left', 'right'))].child == (node2, log_norm)
        node3, log_norm2 = renormalize_log_test_op(node1, axis=('left', 'right'))
        assert (node3 is node2) and (log_norm2 is log_norm)
    
    def test_list_of_nodes_and_tensor_arguments(self):
        net = tk.TensorNetwork()
        nodes = [tk.randn(shape=(2, 3),
                          axes_names=('left', 'right'),
                          network=net)
                 for _ in range(3)]
        
        result = weighted_sum(nodes, [1., 2., 3.])
        assert result.name == 'weighted_sum_test_op'
        expected = sum([w * node.tensor for w, node in zip([1., 2., 3.], nodes)])
        assert torch.allclose(result.tensor, expected)
        
        # Tensors are hashable, they are recorded as any other argument
        matrix = torch.randn(3, 5)
        result = matmul_test_op(nodes[0], matrix, 'right')
        assert result.axes_names == ['left', 'new']
        assert result['new'].is_dangling()
        assert torch.allclose(result.tensor, nodes[0].tensor @ matrix)
    
    def test_stack(self):
        net = tk.TensorNetwork()
        nodes = [tk.randn(shape=(2, 3),
                          axes_names=('left', 'right'),
                          network=net)
                 for _ in range(4)]
        stack_node = tk.stack(nodes)
        
        result = scale_test_op(stack_node)
        assert isinstance(result, tk.StackNode)
        
        unbound = tk.unbind(result)
        for node, unbound_node in zip(nodes, unbound):
            assert torch.allclose(unbound_node.tensor, 2. * node.tensor)
    
    @pytest.mark.parametrize('auto_stack, auto_unbind', STACK_AUTO_CASES)
    def test_in_forward(self, auto_stack, auto_unbind):
        
        class CustomOpTN(tk.TensorNetwork):
            
            def __init__(self):
                super().__init__(name='custom_op_tn')
                self.mats = [tk.randn(shape=(4, 3, 4),
                                      axes_names=('left', 'input', 'right'),
                                      name='mat',
                                      network=self,
                                      param_node=True,
                                      dtype=torch.float64)
                             for _ in range(5)]
                for i in range(4):
                    self.mats[i]['right'] ^ self.mats[i + 1]['left']
            
            def set_data_nodes(self) -> None:
                super().set_data_nodes([mat['input'] for mat in self.mats],
                                       num_batch_edges=1)
            
            def contract(self):
                stack_mats = tk.stack(self.mats)
                stack_data = tk.stack(list(self.data_nodes.values()))
                stack_mats ^ stack_data
                mats = tk.unbind(stack_data @ scale_test_op(stack_mats, 0.5))
                
                result = mats[0]
                log_norm = None
                for mat in mats[1:]:
                    result @= mat
                    result, log_n = renormalize_log_test_op(
                        result, axis=['left', 'right'])
                    if log_norm is None:
                        log_norm = log_n
                    else:
                        log_norm = log_norm + log_n
                
                return result, log_norm
            
            def expected(self, data):
                result = torch.einsum('bi,lir->blr',
                                      data[:, 0],
                                      0.5 * self.mats[0].tensor)
                for i, mat in enumerate(self.mats[1:]):
                    result = torch.einsum('blr,bi,rik->blk',
                                          result,
                                          data[:, i + 1],
                                          0.5 * mat.tensor)
                return result
        
        net = CustomOpTN()
        net.auto_stack = auto_stack
        net.auto_unbind = auto_unbind
        
        for _ in range(2):
            for batch_size in [1, 6]:
                data = torch.randn(batch_size, 5, 3, dtype=torch.float64)
                expected = net.expected(data)
                for _ in range(2):
                    result, log_norm = net(data)
                    assert torch.allclose(
                        result * log_norm.exp()[:, None, None], expected)
            
            net.trace(torch.zeros(1, 5, 3, dtype=torch.float64))
            for batch_size in [1, 6]:
                data = torch.randn(batch_size, 5, 3, dtype=torch.float64)
                expected = net.expected(data)
                for _ in range(2):
                    result, log_norm = net(data)
                    assert torch.allclose(
                        result * log_norm.exp()[:, None, None], expected)
            
            # Gradients flow through custom operations
            net.zero_grad()
            (result.sum() + log_norm.sum()).backward()
            assert all([mat.grad is not None for mat in net.mats])
            
            net.reset()
            assert net.resultant_nodes == dict()
            for mat in net.mats:
                assert mat.successors == dict()
    
    def test_leaf_node_name(self):
        node = tk.randn(shape=(2, 3), name='node')
        with pytest.raises(ValueError):
            node.name = 'scale_test_op'
        assert node.name == 'node'
    
    def test_errors_definition(self):
        def kernel_fn(node):
            return (lambda tensor: tensor), node.axes
        
        # Names of built-in operations
        with pytest.raises(ValueError):
            tk.operation(kernel_fn, name='renormalize')
        
        # Names with blank spaces
        with pytest.raises(ValueError):
            tk.operation(kernel_fn, name='my op')
        
        with pytest.raises(TypeError):
            tk.operation(kernel_fn, name=3)
        
        with pytest.raises(TypeError):
            tk.operation(3)
        
        # Arguments cannot be variable
        def var_args(node, *nodes):
            return (lambda tensor: tensor), node.axes
        
        with pytest.raises(TypeError):
            tk.operation(var_args)
        
        def var_kwargs(node, **kwargs):
            return (lambda tensor: tensor), node.axes
        
        with pytest.raises(TypeError):
            tk.operation(var_kwargs)
        
        # Two different functions cannot share a name
        def scale_test_op(node):
            return (lambda tensor: tensor), node.axes
        
        with pytest.raises(ValueError):
            tk.operation(scale_test_op)
        
        # Unless another name is given
        other_op = tk.operation(scale_test_op, name='other_scale_test_op')
        node = tk.randn(shape=(2, 3))
        assert torch.equal(other_op(node).tensor, node.tensor)
        
        # Redefining the same function is allowed, but only the last
        # definition can be used, since both share resultant nodes
        def kernel_fn(node):
            return (lambda tensor: 2 * tensor), node.axes
        
        old_op = tk.operation(kernel_fn)
        new_op = tk.operation(kernel_fn)
        assert torch.equal(new_op(node).tensor, 2 * node.tensor)
        with pytest.raises(ValueError):
            old_op(node)
        
        # E.g. operations made by the same factory
        def make_scale_op(factor):
            def scale_factory_test_op(node):
                return (lambda tensor: factor * tensor), node.axes
            return tk.operation(scale_factory_test_op)
        
        scale_2 = make_scale_op(2.)
        scale_3 = make_scale_op(3.)
        assert torch.equal(scale_3(node).tensor, 3 * node.tensor)
        with pytest.raises(ValueError):
            scale_2(node)
        
        # Callables without name need ``name``
        class Identity:
            def __call__(self, node):
                return (lambda tensor: tensor), node.axes
        
        with pytest.raises(TypeError):
            tk.operation(Identity())
        identity = tk.operation(Identity(), name='identity_test_op')
        assert torch.equal(identity(node).tensor, node.tensor)
    
    def test_errors_call(self):
        node1 = tk.randn(shape=(2, 3), axes_names=('left', 'right'))
        node2 = tk.randn(shape=(2, 3), axes_names=('left', 'right'))
        
        # No nodes
        with pytest.raises(TypeError):
            scale_test_op(torch.randn(2, 3))
        
        # Nodes in different networks
        with pytest.raises(ValueError):
            weighted_sum([node1, node2], [1., 1.])
        
        # Unhashable arguments
        with pytest.raises(TypeError):
            scale_test_op(node1, {'factor': 2.})
        
        # Wrong arguments
        with pytest.raises(TypeError):
            scale_test_op(node1, 2., 3.)
        
        @tk.operation
        def no_kernel_test_op(node):
            return node.axes
        
        with pytest.raises(TypeError):
            no_kernel_test_op(node1)
        
        @tk.operation
        def wrong_axes_test_op(node):
            return (lambda tensor: tensor), node.axes[0]
        
        with pytest.raises(TypeError):
            wrong_axes_test_op(node1)
        
        @tk.operation
        def other_node_test_op(node):
            return (lambda tensor: tensor), node2.axes
        
        with pytest.raises(ValueError):
            other_node_test_op(node1)
        
        @tk.operation
        def wrong_count_test_op(node):
            return (lambda tensor: (tensor, tensor)), (node.axes, node.axes,
                                                       node.axes)
        
        with pytest.raises(ValueError):
            wrong_count_test_op(node1)
        
        @tk.operation
        def no_tensor_test_op(node):
            return (lambda tensor: tensor.tolist()), node.axes
        
        with pytest.raises(TypeError):
            no_tensor_test_op(node1)
        
        @tk.operation
        def wrong_shape_test_op(node):
            return (lambda tensor: tensor.sum(0)), node.axes
        
        with pytest.raises(ValueError):
            wrong_shape_test_op(node1)


class TestTNModels:  # MARK: TestTNModels

    @pytest.fixture
    def setup_mps(self):

        class MPS(tk.TensorNetwork):

            def __init__(self, image_size, uniform=False):
                super().__init__(name='MPS')

                # Create TN
                input_nodes = []
                for _ in range(image_size[0] * image_size[1]):
                    node = tk.ParamNode(shape=(10, 3, 10),
                                        axes_names=('left', 'input', 'right'),
                                        name='input_node',
                                        network=self)
                    input_nodes.append(node)

                for i in range(len(input_nodes) - 1):
                    input_nodes[i]['right'] ^ input_nodes[i + 1]['left']

                output_node = tk.ParamNode(shape=(10, 10, 10),
                                           axes_names=(
                                               'left', 'output', 'right'),
                                           name='output_node',
                                           network=self)
                output_node['right'] ^ input_nodes[0]['left']
                output_node['left'] ^ input_nodes[-1]['right']

                self.input_nodes = input_nodes
                self.output_node = output_node

                if uniform:
                    uniform_memory = tk.ParamNode(shape=(10, 3, 10),
                                                  axes_names=(
                                                      'left', 'input', 'right'),
                                                  name='virtual_uniform',
                                                  network=self,
                                                  virtual=True)
                    self.uniform_memory = uniform_memory

                # Initialize nodes
                if uniform:
                    std = 1e-9
                    tensor = torch.randn(uniform_memory.shape) * std
                    random_eye = torch.randn(
                        tensor.shape[0], tensor.shape[2]) * std
                    random_eye = random_eye + \
                                 torch.eye(tensor.shape[0], tensor.shape[2])
                    tensor[:, 0, :] = random_eye

                    uniform_memory.tensor = tensor

                    # Memory of each node is just a reference
                    # to the uniform_memory tensor
                    for node in input_nodes:
                        node.set_tensor_from(self.uniform_memory)

                else:
                    std = 1e-9
                    for node in input_nodes:
                        tensor = torch.randn(node.shape) * std
                        random_eye = torch.randn(
                            tensor.shape[0], tensor.shape[2]) * std
                        random_eye = random_eye + \
                                     torch.eye(tensor.shape[0], tensor.shape[2])
                        tensor[:, 0, :] = random_eye

                        node.tensor = tensor

                eye_tensor = torch.eye(output_node.shape[0], output_node.shape[2]) \
                    .view([output_node.shape[0], 1, output_node.shape[2]])
                eye_tensor = eye_tensor.expand(output_node.shape)
                tensor = eye_tensor + std * torch.randn(output_node.shape)

                output_node.tensor = tensor

                self.input_nodes = input_nodes
                self.output_node = output_node

            def set_data_nodes(self) -> None:
                input_edges = []
                for node in self.input_nodes:
                    input_edges.append(node['input'])

                super().set_data_nodes(input_edges, 1)

            def contract(self):
                stack_input = tk.stack(self.input_nodes)
                stack_data = tk.stack(list(self.data_nodes.values()))

                stack_input ^ stack_data
                stack_result = stack_input @ stack_data

                stack_result = tk.unbind(stack_result)

                result = stack_result[0]
                for node in stack_result[1:]:
                    result @= node
                result @= self.output_node

                return result

        return MPS

    def test_mps(self, setup_mps):
        MPS = setup_mps

        image_size = (10, 10)
        mps = MPS(image_size=image_size)

        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        mps = mps.to(device)

        # batch_size x height x width
        image = torch.randn(500, image_size[0], image_size[1])
        image = tk.embeddings.poly(image, axis=1)
        image = image.to(device)
        image = image.view(
            500, 3, image_size[0] * image_size[1]).transpose(1, 2)

        mps.auto_stack = True
        mps.auto_unbind = False
        mps.trace(image)

        # Forward
        for _ in range(5):
            result = mps(image)

    def test_uniform_mps(self, setup_mps):
        MPS = setup_mps

        image_size = (10, 10)
        mps = MPS(image_size=image_size, uniform=True)

        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        mps = mps.to(device)

        # batch_size x height x width
        image = torch.randn(500, image_size[0], image_size[1])
        image = tk.embeddings.poly(image, axis=1)
        image = image.to(device)
        image = image.view(
            500, 3, image_size[0] * image_size[1]).transpose(1, 2)

        mps.auto_stack = True
        mps.auto_unbind = False
        mps.trace(image)

        # Forward
        for _ in range(5):
            result = mps(image)

    @pytest.fixture
    def setup_peps(self):

        class PEPS(tk.TensorNetwork):

            def __init__(self, image_size, uniform=False):
                super().__init__(name='PEPS')

                # Create TN
                input_nodes = []
                for i in range(image_size[0]):
                    aux_lst = []
                    for j in range(image_size[1]):
                        node = tk.ParamNode(shape=(2, 2, 2, 2, 3),
                                            axes_names=(
                                                'left', 'right', 'up', 'down', 'input'),
                                            name=f'input_node_({i},{j})',
                                            network=self)
                        aux_lst.append(node)
                    input_nodes.append(aux_lst)

                for i in range(len(input_nodes)):
                    for j in range(len(input_nodes[i])):
                        if i == (len(input_nodes) - 1):
                            input_nodes[i][j]['down'] ^ input_nodes[0][j]['up']
                        else:
                            input_nodes[i][j]['down'] ^ input_nodes[i + 1][j]['up']

                        if j == (len(input_nodes[i]) - 1):
                            input_nodes[i][j]['right'] ^ input_nodes[i][0]['left']
                        else:
                            input_nodes[i][j]['right'] ^ input_nodes[i][j + 1]['left']

                self.input_nodes = input_nodes

                if uniform:
                    uniform_memory = tk.ParamNode(shape=(2, 2, 2, 2, 3),
                                                  axes_names=(
                                                      'left', 'right', 'up', 'down', 'input'),
                                                  name='virtual_uniform',
                                                  network=self,
                                                  virtual=True)
                    self.uniform_memory = uniform_memory

                # Initialize nodes
                if uniform:
                    std = 1e-9
                    tensor = torch.randn(uniform_memory.shape) * std
                    # random_eye = torch.randn(tensor.shape[0], tensor.shape[2]) * std
                    # random_eye  = random_eye + torch.eye(tensor.shape[0], tensor.shape[2])
                    # tensor[:, 0, :] = random_eye

                    uniform_memory.tensor = tensor

                    # Memory of each node is just a reference
                    # to the uniform_memory tensor
                    for lst in input_nodes:
                        for node in lst:
                            node.set_tensor_from(self.uniform_memory)

                else:
                    std = 1e-9
                    for lst in input_nodes:
                        for node in lst:
                            tensor = torch.randn(node.shape) * std
                            # random_eye = torch.randn(tensor.shape[0], tensor.shape[2]) * std
                            # random_eye  = random_eye + torch.eye(tensor.shape[0], tensor.shape[2])
                            # tensor[:, 0, :] = random_eye

                            node.tensor = tensor

            def set_data_nodes(self) -> None:
                input_edges = []
                for lst in self.input_nodes:
                    for node in lst:
                        input_edges.append(node['input'])

                super().set_data_nodes(input_edges, 1)

            def contract(self):
                all_input_nodes = []
                for lst in self.input_nodes:
                    for node in lst:
                        all_input_nodes.append(node)

                # Contract with data
                stack_input = tk.stack(all_input_nodes)
                stack_data = tk.stack(list(self.data_nodes.values()))

                stack_input['input'] ^ stack_data['feature']
                stack_result = stack_input @ stack_data

                result = tk.unbind(stack_result)

                # Contract TN
                n_rows = len(self.input_nodes)
                n_cols = len(self.input_nodes[0])
                current_2_lines = [result[:n_cols],
                                   result[n_cols:(2 * n_cols)]]
                for i in range(n_rows):
                    if i > 0:
                        for j in range(n_cols):
                            if i < (n_rows - 1):
                                if j == 0:
                                    aux_result = current_2_lines[0][j] @ current_2_lines[0][j + 1]
                                    new_node1, new_node2 = aux_result.split(
                                        node1_axes=['left_0', 'left_1', 'up_0', 'down_0'],
                                        node2_axes=[
                                            'right_0', 'right_1', 'up_1', 'down_1'],
                                        rank=2)
                                    new_node1.get_axis(
                                        'split').name = 'right'
                                    new_node2.get_axis(
                                        'split').name = 'left'
                                    current_2_lines[0][j] = new_node1
                                    current_2_lines[0][j + 1] = new_node2
                                elif j < (n_cols - 1):
                                    aux_result = current_2_lines[0][j] @ current_2_lines[0][j + 1]
                                    new_node1, new_node2 = aux_result.split(node1_axes=['left', 'up_0', 'down_0'],
                                                                            node2_axes=[
                                                                                'right_0', 'right_1', 'up_1', 'down_1'],
                                                                            rank=2)
                                    new_node1.get_axis(
                                        'split').name = 'right'
                                    new_node2.get_axis(
                                        'split').name = 'left'
                                    current_2_lines[0][j] = new_node1
                                    current_2_lines[0][j + 1] = new_node2
                                else:
                                    aux_result = current_2_lines[0][j] @ current_2_lines[0][0]
                                    new_node1, new_node2 = aux_result.split(node1_axes=['left', 'up_0', 'down_0'],
                                                                            node2_axes=[
                                                                                'right', 'up_1', 'down_1'],
                                                                            rank=2)
                                    new_node1.get_axis(
                                        'split').name = 'right'
                                    new_node2.get_axis(
                                        'split').name = 'left'
                                    current_2_lines[0][j] = new_node1
                                    current_2_lines[0][0] = new_node2
                            else:
                                if j == 0:
                                    aux_result = current_2_lines[0][j] @ current_2_lines[0][j + 1]
                                    new_node1, new_node2 = aux_result.split(node1_axes=['left_0', 'left_1'],
                                                                            node2_axes=[
                                                                                'right_0', 'right_1'],
                                                                            rank=2)
                                    new_node1.get_axis(
                                        'split').name = 'right'
                                    new_node2.get_axis(
                                        'split').name = 'left'
                                    current_2_lines[0][j] = new_node1
                                    current_2_lines[0][j + 1] = new_node2
                                elif j < (n_cols - 1):
                                    aux_result = current_2_lines[0][j] @ current_2_lines[0][j + 1]
                                    new_node1, new_node2 = aux_result.split(node1_axes=['left'],
                                                                            node2_axes=[
                                                                                'right_0', 'right_1'],
                                                                            rank=2)
                                    new_node1.get_axis(
                                        'split').name = 'right'
                                    new_node2.get_axis(
                                        'split').name = 'left'
                                    current_2_lines[0][j] = new_node1
                                    current_2_lines[0][j + 1] = new_node2
                                else:
                                    aux_result = current_2_lines[0][j] @ current_2_lines[0][0]
                                    new_node1, new_node2 = aux_result.split(node1_axes=['left'],
                                                                            node2_axes=[
                                                                                'right'],
                                                                            rank=2)
                                    new_node1.get_axis(
                                        'split').name = 'right'
                                    new_node2.get_axis(
                                        'split').name = 'left'
                                    current_2_lines[0][j] = new_node1
                                    current_2_lines[0][0] = new_node2
                    if i < (n_rows - 1):
                        for j in range(n_cols):
                            current_2_lines[1][j] = current_2_lines[0][j] @ current_2_lines[1][j]

                        current_2_lines[0] = current_2_lines[1]
                        if i < (n_rows - 2):
                            current_2_lines[1] = result[(
                                                                i + 2) * n_cols:((i + 3) * n_cols)]

                result = current_2_lines[0][0]
                for node in current_2_lines[0][1:]:
                    result @= node

                return result

        return PEPS

    def test_peps(self, setup_peps):
        PEPS = setup_peps

        image_size = (3, 3)
        peps = PEPS(image_size=image_size)

        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        peps = peps.to(device)

        # batch_size x height x width
        image = torch.randn(500, image_size[0], image_size[1])
        image = tk.embeddings.poly(image, axis=1)
        image = image.to(device)
        image = image.view(
            500, 3, image_size[0] * image_size[1]).transpose(1, 2)

        peps.auto_stack = True
        peps.auto_unbind = False
        peps.trace(image)

        # Forward
        for _ in range(5):
            result = peps(image)

    def test_uniform_peps(self, setup_peps):
        PEPS = setup_peps

        image_size = (3, 3)
        peps = PEPS(image_size=image_size, uniform=True)

        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        peps = peps.to(device)

        # batch_size x height x width
        image = torch.randn(500, image_size[0], image_size[1])
        image = tk.embeddings.poly(image, axis=1)
        image = image.to(device)
        image = image.view(
            500, 3, image_size[0] * image_size[1]).transpose(1, 2)

        peps.auto_stack = True
        peps.auto_unbind = False
        peps.trace(image)

        # Forward
        for _ in range(5):
            result = peps(image)

    def test_convnode(self):
        image = torch.randn(1, 28, 28)  # batch x height x width
        image = tk.embeddings.poly(image, axis=1)
        print(image.shape)  # batch x channels x height x width

        n_channels = 3

        kh, kw = 3, 3  # kernel size
        dh, dw = 3, 3  # stride

        # Manual approach
        patches = image.unfold(2, kh, dh).unfold(3, kw, dw)
        # batch_size, channels, h_windows, w_windows, kh, kw
        print(patches.shape)

        patches = patches.contiguous().view(1, n_channels, -1, kh, kw)
        print(patches.shape)  # batch_size, channels, windows, kh, kw

        nb_windows = patches.size(2)

        # Now we have to shift the windows into the batch dimension.
        # Maybe there is another way without .permute, but this should work
        patches = patches.permute(0, 2, 1, 3, 4)
        print(patches.shape)  # batch_size, nb_windows, channels, kh, kw

        patches = patches.view((*patches.shape[:-2], -1))
        print(patches.shape)  # batch_size, nb_windows, channels, num_input

        patches = patches.transpose(2, 3)
        print(patches.shape)  # batch_size, nb_windows, num_input, channels

        class ConvNode(tk.TensorNetwork):

            def __init__(self, kernel_size, input_dim, output_dim):
                super().__init__(name='ConvTN')

                num_input = kernel_size[0] * kernel_size[1]
                node = tk.ParamNode(shape=(*([input_dim] * num_input), output_dim),
                                    axes_names=(
                                        *(['input'] * num_input), 'output'),
                                    network=self,
                                    name='node')

                tensor = 1e-9 * torch.randn(node.shape)
                tensor[(0,) * (num_input + 1)] = 1.
                node.tensor = tensor

            def set_data_nodes(self) -> None:
                input_edges = []
                for edge in self.edges:
                    if edge.axis1.name != 'output':
                        input_edges.append(edge)

                super().set_data_nodes(input_edges, 2)
                # for data_node in self.data_nodes.values():
                #     data_node.axes[1].name = 'stack'

            def contract(self):
                result = self['node']
                for node in self.data_nodes.values():
                    result @= node
                return result

        convnode = ConvNode(kernel_size=(kh, kw),
                            input_dim=n_channels,
                            output_dim=5)

        convnode.auto_stack = True
        convnode.auto_unbind = False
        convnode.trace(patches)

        # Forward
        for _ in range(5):
            result = convnode(patches)

    def test_conv_mps(self):
        class MPSLayer(tk.TensorNetwork):

            def __init__(self, in_channels, out_channels, kernel_size, bond_dim=10):
                super().__init__(name='MPS')

                input_nodes = []
                for _ in range(kernel_size[0] * kernel_size[1]):
                    node = tk.ParamNode(shape=(bond_dim, in_channels, bond_dim),
                                        axes_names=('left', 'input', 'right'),
                                        name='input_node',
                                        network=self)
                    input_nodes.append(node)

                for i in range(len(input_nodes) - 1):
                    input_nodes[i]['right'] ^ input_nodes[i + 1]['left']

                output_node = tk.ParamNode(shape=(bond_dim, out_channels, bond_dim),
                                           axes_names=(
                                               'left', 'output', 'right'),
                                           name='output_node',
                                           network=self)
                output_node['right'] ^ input_nodes[0]['left']
                output_node['left'] ^ input_nodes[-1]['right']

                std = 1e-9
                for node in input_nodes:
                    tensor = torch.randn(node.shape) * std
                    random_eye = torch.randn(
                        tensor.shape[0], tensor.shape[2]) * std
                    random_eye = random_eye + \
                                 torch.eye(tensor.shape[0], tensor.shape[2])
                    tensor[:, 0, :] = random_eye

                    node.tensor = tensor

                eye_tensor = torch.eye(
                    output_node.shape[0], output_node.shape[2])
                eye_tensor = eye_tensor.view(
                    [output_node.shape[0], 1, output_node.shape[2]])
                eye_tensor = eye_tensor.expand(output_node.shape)
                tensor = eye_tensor + std * torch.randn(output_node.shape)

                output_node.tensor = tensor

                self.input_nodes = input_nodes
                self.output_node = output_node

            def set_data_nodes(self) -> None:
                input_edges = []
                for node in self.input_nodes:
                    input_edges.append(node['input'])

                super().set_data_nodes(input_edges, 2)
                # for data_node in self.data_nodes.values():
                #     data_node.axes[1].name = 'stack_patches'

            def contract(self):
                stack_input = tk.stack(self.input_nodes)
                stack_data = tk.stack(list(self.data_nodes.values()))

                stack_input['input'] ^ stack_data['feature']
                stack_result = stack_input @ stack_data

                # stack_result = stack_result.permute((0, 3, 1, 2))
                stack_result = tk.unbind(stack_result)

                result = stack_result[0]
                for node in stack_result[1:]:
                    result @= node
                result @= self.output_node

                return result

        class ConvNodeLayer(nn.Module):

            def __init__(self,
                         in_channels,
                         out_channels,
                         kernel_size,
                         stride=1,
                         padding=0,
                         dilation=1,
                         example_dims=(28, 28)):
                super().__init__()

                if isinstance(kernel_size, int):
                    kernel_size = (kernel_size, kernel_size)
                elif not isinstance(kernel_size, Sequence):
                    raise TypeError('`kernel_size` must be int or Sequence')

                if isinstance(stride, int):
                    stride = (stride, stride)
                elif not isinstance(stride, Sequence):
                    raise TypeError('`stride` must be int or Sequence')

                if isinstance(padding, int):
                    padding = (padding, padding)
                elif not isinstance(padding, Sequence):
                    raise TypeError('`padding` must be int or Sequence')

                if isinstance(dilation, int):
                    dilation = (dilation, dilation)
                elif not isinstance(dilation, Sequence):
                    raise TypeError('`dilation` must be int or Sequence')

                self.in_channels = in_channels
                self.kernel_size = kernel_size
                self.stride = stride
                self.padding = padding
                self.dilation = dilation

                self.unfold = nn.Unfold(kernel_size=kernel_size,
                                        stride=stride,
                                        padding=padding,
                                        dilation=dilation)

                self.nodelayer = MPSLayer(in_channels=in_channels,
                                          out_channels=out_channels,
                                          kernel_size=kernel_size)

                # Trace TN
                example = torch.zeros(1, in_channels, *example_dims)
                patches = self.unfold(example).transpose(1, 2)
                patches = patches.view(
                     *patches.shape[:-1], self.in_channels, -1)
                patches = patches.transpose(2, 3)

                self.nodelayer.trace(patches)

            def forward(self, image):
                # Input image shape: batch_size x in_channels x height x width

                patches = self.unfold(image).transpose(1, 2)
                # batch_size x nb_windows x (in_channels * nb_pixels)

                patches = patches.view(
                    *patches.shape[:-1], self.in_channels, -1)
                # batch_size x nb_windows x in_channels x nb_pixels

                patches = patches.transpose(2, 3)
                # batch_size x nb_windows x nb_pixels x in_channels

                result = self.nodelayer(patches)
                # batch_size x nb_windows x out_channels

                result = result.transpose(1, 2)
                # batch_size x out_channels x nb_windows

                h_in = image.shape[2]
                w_in = image.shape[3]

                h_out = int((h_in + 2 * self.padding[0] - self.dilation[0] *
                             (self.kernel_size[0] - 1) - 1) / self.stride[0] + 1)
                w_out = int((w_in + 2 * self.padding[1] - self.dilation[1] *
                             (self.kernel_size[1] - 1) - 1) / self.stride[1] + 1)

                result = result.view(*result.shape[:-1], h_out, w_out)
                # batch_size x out_channels x height_out x width_out

                return result

        image = torch.randn(500, 14, 14)  # batch_size x height x width
        image = tk.embeddings.add_ones(image, axis=1)
        print(image.shape)  # batch_size x in_channels x height x width

        model = ConvNodeLayer(2, 5, (3, 3), stride=2,
                              padding=1, example_dims=(14, 14))

        model.nodelayer.auto_stack = True
        model.nodelayer.auto_unbind = False

        # Forward
        for _ in range(5):
            result = model(image)
